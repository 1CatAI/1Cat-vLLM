// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Unit tests for PrefixAwareRouter affinity, hash alignment, failover & proxy.

use axum::http::StatusCode;
use onecat_kv::{PrefixKey, RadixCache};
use serde_json::json;
use tokenizers::Tokenizer;
use tokio::net::TcpListener;

use super::*;

fn make_router(balance_threshold: usize) -> Arc<PrefixAwareRouter> {
    PrefixAwareRouter::new(RouterConfig {
        workers: vec![
            "http://10.10.3.11:18000".to_string(),
            "http://10.10.3.12:18000".to_string(),
            "http://10.10.3.13:18000".to_string(),
        ],
        balance_threshold,
        fail_threshold: 2,
        ..Default::default()
    })
    .unwrap()
}

fn build_wordlevel_tokenizer_json(vocab_size: u32) -> String {
    let entries: Vec<String> = (0..vocab_size).map(|i| format!("\"t{i}\":{i}")).collect();
    format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"WhitespaceSplit"}},"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    )
}

#[test]
fn test_prefix_aware_affinity_routing() {
    let router = make_router(4);
    let shared_sys = "You are a 1Cat SM70 cluster expert helping with CUDA kernel scheduling.";
    let req_a = serde_json::to_vec(&json!({
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Explain WMMA warp tiling"}
        ]
    }))
    .unwrap();
    let req_b = serde_json::to_vec(&json!({
        "messages": [
            {"role": "system", "content": shared_sys},
            {"role": "user", "content": "Explain FlashAttention2 shared memory"}
        ]
    }))
    .unwrap();

    let chunks_a = extract_prefix_chunks(&req_a);
    let chunks_b = extract_prefix_chunks(&req_b);
    assert!(chunks_a.len() >= 4);

    let sel1 = router.select_worker(&chunks_a, &[]).unwrap();
    let w1 = sel1.index;
    sel1.commit_prefix(&chunks_a);
    drop(sel1);

    let sel2 = router.select_worker(&chunks_b, &[]).unwrap();
    assert_eq!(sel2.index, w1);
    assert!(sel2.matched_chunks >= 4);
    assert!(sel2.match_ratio > 0.5);
    sel2.commit_prefix(&chunks_b);
    drop(sel2);

    let cold = extract_prefix_chunks(br#"{"prompt":"Unrelated short query about weather"}"#);
    let sel3 = router.select_worker(&cold, &[]).unwrap();
    assert_ne!(sel3.index, w1);
}

#[test]
fn test_load_imbalance_overrides_prefix_affinity() {
    let router = make_router(2);
    let chunks = extract_prefix_chunks(
        br#"{"messages":[{"role":"system","content":"Long shared prompt prefix for worker 0 affinity test!"}]}"#,
    );

    let g1 = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(g1.index, 0);
    g1.commit_prefix(&chunks);
    let g2 = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(g2.index, 0);
    let g3 = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(g3.index, 0);

    // 3 - 0 > 2 triggers load-imbalance override -> spills off worker 0.
    let g4 = router.select_worker(&chunks, &[]).unwrap();
    assert_ne!(g4.index, 0);

    drop((g1, g2, g3, g4));
    assert_eq!(router.workers()[0].in_flight(), 0);
}

#[test]
fn test_unhealthy_worker_failover_and_circuit_breaker() {
    let router = make_router(4);
    let chunks =
        extract_prefix_chunks(br#"{"prompt":"Shared prompt prefix pinned initially to worker 0"}"#);

    let sel0 = router.select_worker(&chunks, &[]).unwrap();
    let primary = sel0.index;
    sel0.commit_prefix(&chunks);
    drop(sel0);

    router.record_probe_result(primary, false, false);
    assert!(router.workers()[primary].is_healthy());
    router.record_probe_result(primary, false, false);
    assert!(!router.workers()[primary].is_healthy());
    assert_eq!(router.healthy_worker_count(), 2);

    let sel_failover = router.select_worker(&chunks, &[]).unwrap();
    assert_ne!(sel_failover.index, primary);
    drop(sel_failover);

    let peer = (primary + 1) % 3;
    router.record_probe_result(peer, false, true);
    assert!(!router.workers()[peer].is_healthy());
    assert_eq!(router.healthy_worker_count(), 1);

    router.record_probe_result(primary, true, false);
    assert!(router.workers()[primary].is_healthy());
    assert_eq!(router.healthy_worker_count(), 2);

    let prom = router.render_prometheus();
    assert!(prom.contains("onecat_router_workers_healthy 2"));
    assert!(prom.contains("onecat_router_worker_prefix_hits_total"));
}

#[test]
fn test_radix_digest_eliminates_eviction_drift_misrouting() {
    let router = make_router(4);
    let req = serde_json::to_vec(&json!({
        "messages": [
            {"role": "system", "content": "Shared multi-turn system prompt for eviction drift test!"},
            {"role": "user", "content": "Summarize Volta SM70 shared memory bank layout."}
        ]
    }))
    .unwrap();
    let chunks = extract_prefix_chunks(&req);
    assert!(chunks.len() >= 4);

    // Initially local approximate trie routes prefix to worker 0.
    let sel0 = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(sel0.index, 0);
    sel0.commit_prefix(&chunks);
    drop(sel0);
    let sel0_again = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(sel0_again.index, 0);
    drop(sel0_again);

    // Worker 0 evicts this prefix from L1+L2; Worker 1 still reports it in its authoritative digest!
    router.apply_worker_radix_digest(
        0,
        RadixDigestResponse {
            worker_id: "worker-0".to_string(),
            block_size: 16,
            hash_kind: HASH_KIND_BYTE_CHUNK.to_string(),
            l1_blocks: 32,
            l2_blocks: 0,
            hot_hashes: vec![0xDEAD_BEEF],
        },
    );
    router.apply_worker_radix_digest(
        1,
        RadixDigestResponse {
            worker_id: "worker-1".to_string(),
            block_size: 16,
            hash_kind: HASH_KIND_BYTE_CHUNK.to_string(),
            l1_blocks: 16,
            l2_blocks: 64,
            hot_hashes: chunks.clone(),
        },
    );

    // Subsequent request MUST immediately route to true resident worker 1!
    let sel1 = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(sel1.index, 1);
    assert_eq!(sel1.matched_chunks, chunks.len());
    assert!((sel1.match_ratio - 1.0).abs() < 1e-12);
    drop(sel1);

    // Worker 1 later evicts the prefix while Worker 2 retains it in L2 -> immediate switch to 2!
    router.apply_worker_radix_digest(
        1,
        RadixDigestResponse {
            worker_id: "worker-1".to_string(),
            block_size: 16,
            hash_kind: HASH_KIND_BYTE_CHUNK.to_string(),
            l1_blocks: 16,
            l2_blocks: 0,
            hot_hashes: Vec::new(),
        },
    );
    router.apply_worker_radix_digest(
        2,
        RadixDigestResponse {
            worker_id: "worker-2".to_string(),
            block_size: 16,
            hash_kind: HASH_KIND_BYTE_CHUNK.to_string(),
            l1_blocks: 0,
            l2_blocks: 48,
            hot_hashes: chunks.clone(),
        },
    );
    let sel2 = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(sel2.index, 2);
    assert_eq!(sel2.matched_chunks, chunks.len());
}

#[test]
fn test_router_tokenizer_mode_matches_radix_cache_and_routes_warm_worker() {
    let tok_json = build_wordlevel_tokenizer_json(64);
    let tmp_path = std::env::temp_dir().join(format!(
        "onecat_router_tok_{}.json",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::write(&tmp_path, &tok_json).unwrap();

    let router = PrefixAwareRouter::new(RouterConfig {
        workers: vec![
            "http://10.10.3.11:18000".to_string(),
            "http://10.10.3.12:18000".to_string(),
        ],
        tokenizer_path: Some(tmp_path.clone()),
        balance_threshold: 4,
        ..Default::default()
    })
    .unwrap();
    let _ = std::fs::remove_file(&tmp_path);

    assert_eq!(router.hash_kind(), HASH_KIND_TOKEN_CHAIN);

    // Build a 32-token prompt (2 full blocks of 16 tokens).
    let prompt_text = (1..=32)
        .map(|i| format!("t{i}"))
        .collect::<Vec<_>>()
        .join(" ");
    let req_body = serde_json::to_vec(&json!({ "prompt": prompt_text })).unwrap();

    let tok = Tokenizer::from_bytes(tok_json.as_bytes()).unwrap();
    let expected_tokens: Vec<i32> = tok
        .encode(prompt_text.as_str(), false)
        .unwrap()
        .get_ids()
        .iter()
        .map(|&id| id as i32)
        .collect();
    assert_eq!(expected_tokens.len(), 32);

    // Worker RadixCache produces chained FNV-1a hashes for the same tokens.
    let worker_key = PrefixKey::from_tokens(&expected_tokens, 16);
    assert_eq!(worker_key.block_hashes.len(), 2);
    let mut cache = RadixCache::new();
    let block_ids: Vec<i32> = (0..worker_key.block_hashes.len() as i32).collect();
    let _ = cache.insert_from(None, &worker_key.block_hashes, &block_ids, false);
    let hot_hashes = cache.radix_digest(64);
    assert_eq!(hot_hashes.len(), 2);

    // Router's token-chain hashes MUST match onecat_kv::RadixCache 100% identically!
    let router_hashes = router.extract_request_hashes(&req_body);
    assert_eq!(router_hashes, worker_key.block_hashes);

    // Worker 1 holds the warm KV blocks in its /v1/radix_digest.
    router.apply_worker_radix_digest(
        0,
        RadixDigestResponse {
            worker_id: "worker-0".to_string(),
            block_size: 16,
            hash_kind: HASH_KIND_TOKEN_CHAIN.to_string(),
            l1_blocks: 0,
            l2_blocks: 0,
            hot_hashes: Vec::new(),
        },
    );
    router.apply_worker_radix_digest(
        1,
        RadixDigestResponse {
            worker_id: "worker-1".to_string(),
            block_size: 16,
            hash_kind: HASH_KIND_TOKEN_CHAIN.to_string(),
            l1_blocks: 2,
            l2_blocks: 4,
            hot_hashes,
        },
    );

    let sel = router.select_worker(&router_hashes, &[]).unwrap();
    assert_eq!(sel.index, 1);
    assert_eq!(sel.matched_chunks, 2);
    assert!((sel.match_ratio - 1.0).abs() < 1e-12);
    assert!(router.workers()[1].has_authoritative_digest());
    assert_eq!(router.workers()[1].l2_blocks(), 4);
}

#[test]
fn test_router_without_tokenizer_preserves_byte_trie_on_token_chain_digest() {
    let router = make_router(4);
    assert_eq!(router.hash_kind(), HASH_KIND_BYTE_CHUNK);

    let req = serde_json::to_vec(&json!({
        "messages": [
            {"role": "system", "content": "Long shared prompt prefix cached in byte-chunk trie on worker 0!"}
        ]
    }))
    .unwrap();
    let chunks = router.extract_request_hashes(&req);
    assert!(chunks.len() >= 4);

    // Commit prefix to worker 0.
    let sel0 = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(sel0.index, 0);
    sel0.commit_prefix(&chunks);
    drop(sel0);

    // Worker 0 reports a token_chain_v1 digest -> different hash domain than byte_chunk_v1!
    router.apply_worker_radix_digest(
        0,
        RadixDigestResponse {
            worker_id: "worker-0".to_string(),
            block_size: 16,
            hash_kind: HASH_KIND_TOKEN_CHAIN.to_string(),
            l1_blocks: 24,
            l2_blocks: 64,
            hot_hashes: vec![0x1111, 0x2222],
        },
    );

    // Stats MUST update while preserving local byte-chunk trie hits!
    assert_eq!(router.workers()[0].l1_blocks(), 24);
    assert_eq!(router.workers()[0].l2_blocks(), 64);
    assert_eq!(router.workers()[0].digest_updates(), 1);
    assert!(!router.workers()[0].has_authoritative_digest());

    let sel1 = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(sel1.index, 0);
    assert_eq!(sel1.matched_chunks, chunks.len());
}

#[tokio::test]
async fn test_radix_digest_http_heartbeat_reroutes_after_worker_eviction() {
    use axum::extract::State;
    use axum::routing::get;
    use axum::{Json, Router};

    async fn mock_digest(
        State(st): State<Arc<Mutex<RadixDigestResponse>>>,
    ) -> Json<RadixDigestResponse> {
        let resp = st.lock().map(|d| d.clone()).unwrap_or_default();
        Json(resp)
    }

    let chunks = extract_prefix_chunks(
        br#"{"messages":[{"role":"system","content":"Authoritative HTTP /v1/radix_digest live heartbeat prefix!"}]}"#,
    );
    assert!(chunks.len() >= 3);

    let d0 = Arc::new(Mutex::new(RadixDigestResponse {
        worker_id: "w0".to_string(),
        block_size: 16,
        hash_kind: HASH_KIND_BYTE_CHUNK.to_string(),
        l1_blocks: 12,
        l2_blocks: 20,
        hot_hashes: chunks.clone(),
    }));
    let d1 = Arc::new(Mutex::new(RadixDigestResponse {
        worker_id: "w1".to_string(),
        block_size: 16,
        hash_kind: HASH_KIND_BYTE_CHUNK.to_string(),
        l1_blocks: 4,
        l2_blocks: 0,
        hot_hashes: Vec::new(),
    }));

    let l0 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr0 = l0.local_addr().unwrap();
    let s0 = tokio::spawn({
        let d0 = Arc::clone(&d0);
        async move {
            let app = Router::new()
                .route("/v1/radix_digest", get(mock_digest))
                .with_state(d0);
            let _ = axum::serve(l0, app).await;
        }
    });

    let l1 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr1 = l1.local_addr().unwrap();
    let s1 = tokio::spawn({
        let d1 = Arc::clone(&d1);
        async move {
            let app = Router::new()
                .route("/v1/radix_digest", get(mock_digest))
                .with_state(d1);
            let _ = axum::serve(l1, app).await;
        }
    });

    let router = PrefixAwareRouter::new(RouterConfig {
        workers: vec![format!("http://{addr0}"), format!("http://{addr1}")],
        balance_threshold: 4,
        ..Default::default()
    })
    .unwrap();

    // 1. Poll once -> worker 0 holds the hot prefix.
    router.poll_radix_digests_once().await;
    assert_eq!(router.workers()[0].l1_blocks(), 12);
    assert_eq!(router.workers()[0].l2_blocks(), 20);
    let sel_a = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(sel_a.index, 0);
    drop(sel_a);

    // 2. Worker 0 evicts the prefix while Worker 1 retains it in L1+L2.
    {
        let mut g0 = d0.lock().unwrap();
        g0.hot_hashes = vec![0xCAFE];
        g0.l1_blocks = 8;
        g0.l2_blocks = 0;
    }
    {
        let mut g1 = d1.lock().unwrap();
        g1.hot_hashes = chunks.clone();
        g1.l1_blocks = 6;
        g1.l2_blocks = 18;
    }

    // 3. Background heartbeat task refreshes both workers automatically!
    let hb =
        spawn_radix_digest_heartbeat_with_interval(Arc::clone(&router), Duration::from_millis(25));
    let mut synced = false;
    for _ in 0..80 {
        if router.workers()[0].digest_updates() >= 2 && router.workers()[1].digest_updates() >= 2 {
            synced = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    hb.abort();
    assert!(
        synced,
        "heartbeat task did not poll /v1/radix_digest in time"
    );

    // 4. Subsequent request immediately routes to Worker 1 (true resident worker)!
    let sel_b = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(sel_b.index, 1);
    assert_eq!(sel_b.matched_chunks, chunks.len());
    assert_eq!(router.workers()[1].l2_blocks(), 18);

    s0.abort();
    s1.abort();
}

#[tokio::test]
async fn test_router_proxy_no_pre_2xx_trie_mutation_embeddings_and_x_api_key() {
    use axum::body::Body;
    use axum::extract::State;
    use axum::http::{HeaderMap, Request};
    use axum::routing::{get, post};
    use axum::{Json, Router};
    use tower::ServiceExt;

    let saw_x_api_key = Arc::new(AtomicBool::new(false));
    let fail_chat = Arc::new(AtomicBool::new(true));

    let l0 = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr0 = l0.local_addr().unwrap();
    let s0 = tokio::spawn({
        let saw_key = Arc::clone(&saw_x_api_key);
        let fail = Arc::clone(&fail_chat);
        async move {
            let app = Router::new()
                .route(
                    "/v1/models",
                    get(
                        |headers: HeaderMap,
                         State((seen, _)): State<(Arc<AtomicBool>, Arc<AtomicBool>)>| async move {
                            if headers.get("x-api-key").and_then(|v| v.to_str().ok())
                                == Some("secret-k")
                            {
                                seen.store(true, Ordering::Release);
                            }
                            Json(json!({"object": "list", "data": []}))
                        },
                    ),
                )
                .route(
                    "/v1/embeddings",
                    post(|| async {
                        (
                            StatusCode::OK,
                            Json(json!({"object": "list", "data": [{"embedding": [1.0, 0.0]}]})),
                        )
                    }),
                )
                .route(
                    "/v1/chat/completions",
                    post(
                        |State((_, should_fail)): State<(Arc<AtomicBool>, Arc<AtomicBool>)>| async move {
                            if should_fail.load(Ordering::Acquire) {
                                (
                                    StatusCode::INTERNAL_SERVER_ERROR,
                                    Json(json!({"error": {"message": "boom"}})),
                                )
                            } else {
                                (StatusCode::OK, Json(json!({"id": "ok"})))
                            }
                        },
                    ),
                )
                .with_state((saw_key, fail));
            let _ = axum::serve(l0, app).await;
        }
    });

    let router = PrefixAwareRouter::new(RouterConfig {
        workers: vec![format!("http://{addr0}")],
        api_key: Some("secret-k".to_string()),
        ..Default::default()
    })
    .unwrap();
    let app = build_dp_router(Arc::clone(&router));

    // 1. GET /v1/models forwards x-api-key.
    let models_req = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .header("x-api-key", "secret-k")
        .body(Body::empty())
        .unwrap();
    let models_resp = app.clone().oneshot(models_req).await.unwrap();
    assert_eq!(models_resp.status(), StatusCode::OK);
    assert!(saw_x_api_key.load(Ordering::Acquire));

    // 2. POST /v1/embeddings is mounted and returns 200 OK.
    let emb_req = Request::builder()
        .method("POST")
        .uri("/v1/embeddings")
        .header("x-api-key", "secret-k")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"model":"m","input":"hello"}"#))
        .unwrap();
    let emb_resp = app.clone().oneshot(emb_req).await.unwrap();
    assert_eq!(emb_resp.status(), StatusCode::OK);

    // 3. Failing 500 POST /v1/chat/completions must NOT commit prefix into trie.
    let payload = r#"{"messages":[{"role":"system","content":"Long prefix that must not be committed on HTTP 500 failure!"}]}"#;
    let chunks = router.extract_request_hashes(payload.as_bytes());
    let fail_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("x-api-key", "secret-k")
        .header("content-type", "application/json")
        .body(Body::from(payload))
        .unwrap();
    let fail_resp = app.clone().oneshot(fail_req).await.unwrap();
    assert_eq!(fail_resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let probe_after_fail = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(probe_after_fail.matched_chunks, 0);
    drop(probe_after_fail);

    // 4. Succeeding 200 POST /v1/chat/completions commits prefix into trie.
    fail_chat.store(false, Ordering::Release);
    let ok_req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("x-api-key", "secret-k")
        .header("content-type", "application/json")
        .body(Body::from(payload))
        .unwrap();
    let ok_resp = app.oneshot(ok_req).await.unwrap();
    assert_eq!(ok_resp.status(), StatusCode::OK);
    let probe_after_ok = router.select_worker(&chunks, &[]).unwrap();
    assert_eq!(probe_after_ok.matched_chunks, chunks.len());

    s0.abort();
}
