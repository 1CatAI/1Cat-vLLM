// SPDX-License-Identifier: Apache-2.0
// Unit tests for `onecat verify` golden matrix & baseline gating (`verify_ci.rs`).

use super::*;

#[test]
fn nvidia_smi_csv_checks_clocks_and_ecc() {
    let csv = "0, Tesla V100-SXM2-32GB, 1530, 0, 128\n1, Tesla V100-SXM2-32GB, 1380, N/A, 256\n2, Tesla V100-SXM2-32GB, 1530, 3, 512\n";
    let (gpus, v) = parse_nvidia_smi_csv(csv, 1500);
    assert_eq!(gpus.len(), 3);
    assert_eq!(gpus[1].ecc, None);
    assert_eq!(v.len(), 3);
    assert!(!parse_nvidia_smi_csv("", 1500).1.is_empty());
    assert!(v[1].contains("GPU 1 SM clock 1380"));
    assert!(v[2].contains("GPU 2 uncorrected ECC errors = 3"));
}

#[test]
fn bench_report_parsing_and_threshold_gates() {
    let sample = "  total_ready_s   : 5.420 s\nTokens : [791, 6864, 315, 9822, 374]\n1024  92.10  11118.3  8.25  121.2  31.50  3.82\n  -> streams=8 ttft_min=88.10ms ttft_p50=90.00ms ttft_max=92.10ms spread=4.00ms wall=612.00ms\n";
    let parsed = parse_bench_output(sample);
    assert_eq!(parsed.ready_s, Some(5.42));
    assert_eq!(parsed.token_prefix, vec![791, 6864, 315, 9822, 374]);
    assert_eq!(parsed.rows.len(), 1);
    assert_eq!(parsed.rows[0].decode_tps, 121.2);
    assert_eq!(parsed.rows[0].ms_per_round, Some(31.50));

    let ok = BenchGateThresholds {
        expected_token_prefix: vec![791, 6864, 315],
        max_ready_s: 10.0,
        min_decode_tps: Some(122.0),
        max_ms_per_round: Some(31.0),
        max_regression_pct: 3.0,
    };
    assert!(evaluate_bench_gates("qwen4", &parsed, &ok).is_empty());

    let bad = BenchGateThresholds {
        expected_token_prefix: vec![791, 9999],
        max_ready_s: 4.0,
        min_decode_tps: Some(140.0),
        max_ms_per_round: Some(25.0),
        max_regression_pct: 3.0,
    };
    assert_eq!(evaluate_bench_gates("qwen4", &parsed, &bad).len(), 4);
    let mut partial = parsed.clone();
    partial.ready_s = None;
    partial.rows[0].ms_per_round = None;
    assert_eq!(evaluate_bench_gates("qwen4", &partial, &ok).len(), 2);
    let mut broken = parsed.clone();
    broken.rows.push(parsed.rows[0].clone());
    broken.rows[1].decode_tps = f64::NAN;
    assert!(!evaluate_bench_gates("qwen4", &broken, &ok).is_empty());
}

#[test]
fn golden_checks_require_the_served_model_and_correct_final_answer() {
    let health = json!({"model":"demo","status":"ok","ready_secs":2});
    assert!(check_health(&health, "demo", 3.0).is_ok());
    assert!(check_health(&health, "other", 3.0).is_err());
    assert!(check_health(&json!({"model":"demo","status":"error"}), "demo", 3.0).is_err());
    let expected = json!({"chickens":23,"rabbits":12});
    let mut resp = json!({"model":"demo","usage":{"prompt_tokens":32,"completion_tokens":12},
        "choices":[{"finish_reason":"stop","message":{"content":expected.to_string()}}]});
    assert!(check_answer(&resp, "demo", &expected).is_ok());
    resp["choices"][0]["finish_reason"] = json!("length");
    assert!(check_answer(&resp, "demo", &expected).is_err());
    resp["choices"][0]["finish_reason"] = json!("stop");
    resp["choices"][0]["message"]["reasoning_content"] = json!(expected.to_string());
    for bad in [
        "",
        "12 chickens, 23 rabbits",
        r#"{"chickens":12,"rabbits":23}"#,
        "def binary_search(a,t): return -1",
    ] {
        resp["choices"][0]["message"]["content"] = json!(bad);
        assert!(check_answer(&resp, "demo", &expected).is_err());
    }
}

#[test]
fn incomplete_or_slow_http_baselines_fail() {
    let suite = json!({"cases": [{"name": "math_chicken_rabbit", "output_tps": 90.0}]});
    for base in [
        json!({}),
        json!({"prompts":[]}),
        json!({"prompts":[{"name":"math","tps":100}]}),
    ] {
        let mut fails = Vec::new();
        let checks = check_http_baseline(&suite, &base, 3.0, &mut fails);
        assert_eq!(fails.len(), 1);
        if !checks.is_empty() {
            assert_eq!(checks[0]["passed"], json!(false));
        }
    }
}

#[test]
fn verify_scope_and_http_baseline_validation_are_strict() {
    assert_eq!(
        resolve_verify_scope(true, false, false),
        "smoke (no regression baseline)"
    );
    assert_eq!(resolve_verify_scope(true, false, true), "baseline");
    assert_eq!(
        resolve_verify_scope(true, true, false),
        "prefix_contract (no regression baseline)"
    );
    assert_eq!(
        resolve_verify_scope(true, true, true),
        "baseline+prefix_contract"
    );
    assert_eq!(resolve_verify_scope(false, false, true), "baseline");

    for bad in [
        json!({}),
        json!({"prompts": []}),
        json!({"prompts": [{"name": "", "tps": 10.0}]}),
        json!({"prompts": [{"name": "math", "tps": 0.0}]}),
        json!({"prompts": [{"name": "math", "tps": -5.0}]}),
        json!({"prompts": [{"name": "math"}]}),
    ] {
        assert!(validate_http_baseline(&bad).is_err(), "should fail: {bad}");
    }

    let ok_base = json!({
        "prompts": [
            {"name": "math_chicken_rabbit", "tps": 50.0},
            {"name": "code_binary_search", "tps": 50.0},
            {"name": "zh_kv_cache", "tps": 50.0},
            {"name": "niah_4k", "tps": 50.0}
        ]
    });
    assert!(validate_http_baseline(&ok_base).is_ok());

    let suite = json!({
        "cases": [
            {"name": "math_chicken_rabbit", "output_tps": 60.0},
            {"name": "code_binary_search", "output_tps": 60.0},
            {"name": "zh_kv_cache", "output_tps": 60.0},
            {"name": "niah_4k", "output_tps": 60.0}
        ]
    });
    let mut pass_fails = Vec::new();
    let pass_rows = check_http_baseline(&suite, &ok_base, 3.0, &mut pass_fails);
    assert!(pass_fails.is_empty());
    assert_eq!(pass_rows.len(), 4);
    assert!(pass_rows.iter().all(|r| r["passed"] == json!(true)));

    let high_base = json!({
        "prompts": [
            {"name": "math_chicken_rabbit", "tps": 1_000_000_000.0},
            {"name": "code_binary_search", "tps": 1_000_000_000.0},
            {"name": "zh_kv_cache", "tps": 1_000_000_000.0},
            {"name": "niah_4k", "tps": 1_000_000_000.0}
        ]
    });
    let mut high_fails = Vec::new();
    let high_rows = check_http_baseline(&suite, &high_base, 3.0, &mut high_fails);
    assert_eq!(high_fails.len(), 4);
    assert_eq!(high_rows.len(), 4);
    assert!(high_rows.iter().all(|r| r["passed"] == json!(false)));
}

#[tokio::test]
async fn prefix_contract_rejects_empty_baseline_json_before_passing() {
    let dir = std::env::temp_dir().join(format!("onecat-rsi0085-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let base_path = dir.join("empty.json");
    let out_path = dir.join("out.json");
    fs::write(&base_path, "{}\n").unwrap();

    let res = run_verify(VerifyArgs {
        binary: None,
        models_root: None,
        packs_root: None,
        base_url: Some("http://127.0.0.1:9".into()),
        cold_base_url: None,
        model: Some("demo".into()),
        baseline_json: Some(base_path.clone()),
        max_regression_pct: 3.0,
        max_ready_s: 360.0,
        min_sm_mhz: 1500,
        tp: None,
        skip_hw_check: true,
        no_spec_dynamic: false,
        prefix_contract: true,
        max_prefix_logprob_delta: 0.02,
        json_out: Some(out_path.clone()),
    })
    .await;

    assert!(res.is_err(), "empty baseline must fail closed");
    let report: Value = serde_json::from_str(&fs::read_to_string(&out_path).unwrap()).unwrap();
    assert_eq!(report["mode"], json!("http"));
    assert_eq!(report["scope"], json!("baseline+prefix_contract"));
    assert_eq!(report["passed"], json!(false));
    assert!(!report["failures"].as_array().unwrap().is_empty());

    let _ = fs::remove_file(&base_path);
    let _ = fs::remove_file(&out_path);
    let _ = fs::remove_dir(&dir);
}

async fn read_http_request(
    stream: &mut tokio::net::TcpStream,
) -> Option<(String, String, Vec<u8>)> {
    use tokio::io::AsyncReadExt;
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.lines();
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let content_len: usize = lines
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            k.eq_ignore_ascii_case("content-length")
                .then(|| v.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    while buf.len() < header_end + content_len {
        let n = stream.read(&mut tmp).await.ok()?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = buf[header_end..buf.len().min(header_end + content_len)].to_vec();
    Some((method, path, body))
}

fn mock_chat_response(content: &str, cached: u64) -> Value {
    let answer = if content.contains("chickens and rabbits") {
        r#"{"chickens":23,"rabbits":12}"#.to_string()
    } else if content.contains("binary_search") {
        "[0, 2, 4, -1, -1]".to_string()
    } else if content.contains("KV Cache") {
        r#"["B","C"]"#.to_string()
    } else if let Some(rest) = content.split("The archive access number is ").nth(1) {
        rest.split('.').next().unwrap_or("0").trim().to_string()
    } else if content.contains("COBALT-91") {
        r#"{"status":"ok","code":200,"tag":"COBALT-91"}"#.to_string()
    } else if content.contains("19 times 24 plus 73") {
        "529".to_string()
    } else if content.contains("ORION-7742") {
        "ORION-7742".to_string()
    } else {
        "SELECT COUNT(*) FROM orders WHERE amount > 100;".to_string()
    };
    json!({
        "model": "demo",
        "usage": {
            "prompt_tokens": 1137,
            "completion_tokens": 12,
            "prompt_tokens_details": {"cached_tokens": cached}
        },
        "choices": [{
            "finish_reason": "stop",
            "token_ids": [101, 102, 103],
            "message": {"content": answer}
        }]
    })
}

async fn spawn_mock_verify_server(is_cold: bool) -> (String, tokio::task::JoinHandle<()>) {
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};
    use tokio::io::AsyncWriteExt;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let primed: Arc<Mutex<HashSet<Vec<i64>>>> = Arc::new(Mutex::new(HashSet::new()));
    let seen_full: Arc<Mutex<HashSet<Vec<i64>>>> = Arc::new(Mutex::new(HashSet::new()));
    let seen_chat: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));

    let handle = tokio::spawn(async move {
        loop {
            let Ok((mut stream, _)) = listener.accept().await else {
                break;
            };
            let primed = Arc::clone(&primed);
            let seen_full = Arc::clone(&seen_full);
            let seen_chat = Arc::clone(&seen_chat);
            tokio::spawn(async move {
                let Some((method, path, body)) = read_http_request(&mut stream).await else {
                    return;
                };
                let resp = match (method.as_str(), path.as_str()) {
                    ("GET", "/health") => json!({
                        "model": "demo",
                        "status": "ok",
                        "ready": true,
                        "ready_secs": 1.5
                    }),
                    ("GET", "/v1/1cat/status") => json!({
                        "requests": {"running": 0, "waiting": 0},
                        "kv": {"blocks_free": 100, "blocks_total": 100}
                    }),
                    ("POST", "/tokenize") => {
                        let req: Value = serde_json::from_slice(&body).unwrap_or_default();
                        if let Some(prompt) = req["prompt"].as_str() {
                            let toks: Vec<i64> = if prompt.contains("quick brown fox") {
                                crate::verify_prefix_fixture::QWEN_FOX_SEED.to_vec()
                            } else if prompt.contains("Sample 3 context:") {
                                crate::verify_prefix_fixture::QWEN_SAMPLE3_PREFIX.to_vec()
                            } else {
                                vec![777, 778, 779, 780, 781]
                            };
                            json!({"count": toks.len(), "tokens": toks})
                        } else {
                            let content =
                                req["messages"][0]["content"].as_str().unwrap_or_default();
                            let pad_words = content
                                .split("note:")
                                .nth(1)
                                .map(|s| s.matches(" pad").count())
                                .unwrap_or(0);
                            let count = 1100 + pad_words;
                            let tag = content.lines().next().unwrap_or("x").as_bytes()[0] as i64;
                            let toks: Vec<i64> =
                                (0..count).map(|i| tag * 10_000 + i as i64).collect();
                            json!({"count": count, "tokens": toks})
                        }
                    }
                    ("POST", "/v1/completions") => {
                        let req: Value = serde_json::from_slice(&body).unwrap_or_default();
                        let ids: Vec<i64> = req["prompt"]
                            .as_array()
                            .map(|a| a.iter().filter_map(Value::as_i64).collect())
                            .unwrap_or_default();
                        let len = ids.len();
                        let mut cached = 0u64;
                        let mut lp = -0.1000f64;
                        if !is_cold {
                            if len == 1024 || len == 1040 {
                                primed.lock().unwrap().insert(ids.clone());
                            } else if seen_full.lock().unwrap().contains(&ids) {
                                cached = if len == 1077 { 1072 } else { 1136 };
                                lp = -0.1042;
                            } else if len >= 1040 && primed.lock().unwrap().contains(&ids[..1040]) {
                                cached = 1024;
                                lp = -0.1000;
                            } else if len >= 1024 && primed.lock().unwrap().contains(&ids[..1024]) {
                                cached = 1008;
                                lp = -0.1042;
                                seen_full.lock().unwrap().insert(ids.clone());
                            }
                        }
                        json!({
                            "model": "demo",
                            "usage": {
                                "prompt_tokens": len,
                                "completion_tokens": 1,
                                "prompt_tokens_details": {"cached_tokens": cached}
                            },
                            "choices": [{
                                "token_ids": [33075],
                                "logprobs": {
                                    "top_logprobs": [{" jumps": lp, " pang": lp - 1.0}]
                                }
                            }]
                        })
                    }
                    ("POST", "/v1/chat/completions") => {
                        let req: Value = serde_json::from_slice(&body).unwrap_or_default();
                        let content = req["messages"][0]["content"].as_str().unwrap_or_default();
                        let cached = if is_cold {
                            0
                        } else if !seen_chat.lock().unwrap().insert(content.to_string()) {
                            1136
                        } else {
                            1008
                        };
                        mock_chat_response(content, cached)
                    }
                    _ => json!({"error": "not found"}),
                };
                let bytes = serde_json::to_vec(&resp).unwrap();
                let header = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    bytes.len()
                );
                let _ = stream.write_all(header.as_bytes()).await;
                let _ = stream.write_all(&bytes).await;
            });
        }
    });
    (format!("http://{addr}"), handle)
}

#[tokio::test]
async fn verify_prefix_contract_enforces_baselines_and_reports_paired_vs_unpaired_delta() {
    let dir = std::env::temp_dir().join(format!("onecat-rsi0085-e2e-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let ok_path = dir.join("ok.json");
    let high_path = dir.join("high.json");
    fs::write(
        &ok_path,
        r#"{"prompts":[{"name":"math_chicken_rabbit","tps":0.1},{"name":"code_binary_search","tps":0.1},{"name":"zh_kv_cache","tps":0.1},{"name":"niah_4k","tps":0.1}]}"#,
    )
    .unwrap();
    fs::write(
        &high_path,
        r#"{"prompts":[{"name":"math_chicken_rabbit","tps":1000000000},{"name":"code_binary_search","tps":1000000000},{"name":"zh_kv_cache","tps":1000000000},{"name":"niah_4k","tps":1000000000}]}"#,
    )
    .unwrap();

    let mk_args =
        |base: String, cold: Option<String>, baseline: Option<PathBuf>, out: PathBuf| VerifyArgs {
            binary: None,
            models_root: None,
            packs_root: None,
            base_url: Some(base),
            cold_base_url: cold,
            model: Some("demo".into()),
            baseline_json: baseline,
            max_regression_pct: 3.0,
            max_ready_s: 360.0,
            min_sm_mhz: 1500,
            tp: None,
            skip_hw_check: true,
            no_spec_dynamic: false,
            prefix_contract: true,
            max_prefix_logprob_delta: 0.02,
            json_out: Some(out),
        };

    // 1. Single-server --prefix-contract (no baseline): delta must be null (unmeasured).
    let (warm1, h1) = spawn_mock_verify_server(false).await;
    let out1 = dir.join("single_nobase.json");
    run_verify(mk_args(warm1, None, None, out1.clone()))
        .await
        .unwrap();
    let r1: Value = serde_json::from_str(&fs::read_to_string(&out1).unwrap()).unwrap();
    assert_eq!(
        r1["scope"],
        json!("prefix_contract (no regression baseline)")
    );
    assert_eq!(r1["passed"], json!(true));
    assert_eq!(r1["prefix_contract"]["paired_cold_server"], json!(false));
    assert_eq!(
        r1["prefix_contract"]["cold_warm_comparison"],
        json!("unmeasured_no_cold_server")
    );
    assert_eq!(
        r1["prefix_contract"]["observed_max_real_lp_delta"],
        json!(null)
    );
    assert_eq!(
        r1["prefix_contract"]["synthetic_fixture"]["is_frozen_rsi0060"],
        json!(true)
    );
    h1.abort();

    // 2. Single-server --prefix-contract + 1e9 high baseline: must FAIL with 4 regressions & null delta.
    let (warm2, h2) = spawn_mock_verify_server(false).await;
    let out2 = dir.join("single_high.json");
    assert!(
        run_verify(mk_args(warm2, None, Some(high_path.clone()), out2.clone()))
            .await
            .is_err()
    );
    let r2: Value = serde_json::from_str(&fs::read_to_string(&out2).unwrap()).unwrap();
    assert_eq!(r2["scope"], json!("baseline+prefix_contract"));
    assert_eq!(r2["passed"], json!(false));
    assert_eq!(r2["failures"].as_array().unwrap().len(), 4);
    assert_eq!(r2["baseline_checks"].as_array().unwrap().len(), 4);
    assert_eq!(
        r2["prefix_contract"]["observed_max_real_lp_delta"],
        json!(null)
    );
    h2.abort();

    // 3. Dual-server --prefix-contract + reachable baseline: must PASS with real measured float delta.
    let (warm3, hw3) = spawn_mock_verify_server(false).await;
    let (cold3, hc3) = spawn_mock_verify_server(true).await;
    let out3 = dir.join("dual_ok.json");
    run_verify(mk_args(
        warm3,
        Some(cold3),
        Some(ok_path.clone()),
        out3.clone(),
    ))
    .await
    .unwrap();
    let r3: Value = serde_json::from_str(&fs::read_to_string(&out3).unwrap()).unwrap();
    assert_eq!(r3["scope"], json!("baseline+prefix_contract"));
    assert_eq!(r3["passed"], json!(true));
    assert_eq!(r3["baseline_checks"].as_array().unwrap().len(), 4);
    assert!(
        r3["baseline_checks"]
            .as_array()
            .unwrap()
            .iter()
            .all(|c| c["passed"] == json!(true))
    );
    assert_eq!(r3["prefix_contract"]["paired_cold_server"], json!(true));
    assert_eq!(
        r3["prefix_contract"]["cold_warm_comparison"],
        json!("measured")
    );
    let measured = r3["prefix_contract"]["observed_max_real_lp_delta"]
        .as_f64()
        .unwrap();
    assert!((measured - 0.0042).abs() < 1e-6, "got {measured}");
    assert_eq!(
        r3["prefix_contract"]["synthetic_fixture"]["cross_chunk_telemetry"]["same_top1"],
        json!(true)
    );
    assert!(r3["prefix_contract"]["same_chunk_grid_exact"].is_object());
    hw3.abort();
    hc3.abort();

    let _ = fs::remove_dir_all(&dir);
}
