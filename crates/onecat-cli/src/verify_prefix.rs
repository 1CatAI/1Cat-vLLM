// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Normal-Path Prefix-Cache Numerical Contract Verifier.
//
// Enforces bounded numerical error & task-quality equivalence across FP16 and INT8
// KV codecs while preserving full prefix-cache hits (1008 / 1072 / 1136) and
// production throughput (per docs/contributing/1cat-development.md §5):
//   1. Real-domain single-token probes (1137t, cold=0 vs warm=1008 vs replay>=1136):
//      100% top-1 agreement, max |Δlogprob| <= max_prefix_logprob_delta (default 0.02),
//      replay exactness (<= 1e-4), zero non-finite logprobs.
//   2. Real multi-token QA tasks (1137t, 64 output tokens, cold=0 vs warm=1008 vs replay):
//      100% full token-ID match + task-quality content pass.
//   3. Frozen RSI-0060 1077-token fixture (`sha256 = d0999090...`):
//      - Hard gate: exact SHA-256 match for Qwen tokenization, `cached=1008` warm hit,
//        `cached=1072` replay exactness (`<= 1e-4`), cross-chunk top-1 agreement
//        (`cold == warm(1008)`), same-chunk-grid exactness (`cached=1024 vs cold=0`,
//        `<= 1e-4`), zero non-finite logprobs, and zero KV leak.
//      - Separate telemetry: cross-chunk `top1_lp_delta` & `max_shared_lp_delta`.

use std::time::Duration;

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

use crate::verify_prefix_fixture::{
    FROZEN_RSI0060_INT8_SHA256, build_frozen_rsi0060_fixture, sha256_compact_i64_line,
};

const EXACT_TOL: f64 = 1e-4;
const REAL_TARGET_LEN: usize = 1137;
const PRIME_PREFIX_LEN: usize = 1024;
const EXPECTED_WARM_HIT: u64 = 1008;
const EXPECTED_ALIGNED_HIT: u64 = 1024;
const EXPECTED_REPLAY_REAL_HIT: u64 = 1136;
const EXPECTED_REPLAY_SYNTH_HIT: u64 = 1072;

type QaSpec = (&'static str, &'static str, fn(&str) -> bool);

#[derive(Debug, Clone)]
pub(crate) struct PrefixContractConfig<'a> {
    pub(crate) warm_base_url: &'a str,
    pub(crate) cold_base_url: Option<&'a str>,
    pub(crate) model: &'a str,
    pub(crate) max_logprob_delta: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ProbeOutcome {
    pub(crate) prompt_tokens: u64,
    pub(crate) cached_tokens: u64,
    pub(crate) top1_id: i64,
    pub(crate) top1_lp: f64,
    pub(crate) top5: Vec<(String, f64)>,
    pub(crate) all_finite: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct QaOutcome {
    pub(crate) prompt_tokens: u64,
    pub(crate) cached_tokens: u64,
    pub(crate) token_ids: Vec<i64>,
    pub(crate) answer: String,
}

fn parse_probe_outcome(resp: &Value) -> Result<ProbeOutcome> {
    let prompt_tokens = resp["usage"]["prompt_tokens"]
        .as_u64()
        .context("missing usage.prompt_tokens")?;
    let cached_tokens = resp["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    let choice = &resp["choices"][0];
    let top1_id = choice["token_ids"][0]
        .as_i64()
        .context("missing choices[0].token_ids[0]")?;
    let top_map = choice["logprobs"]["top_logprobs"][0]
        .as_object()
        .context("missing choices[0].logprobs.top_logprobs[0]")?;
    let mut top5 = Vec::with_capacity(top_map.len());
    let mut all_finite = true;
    for (k, v) in top_map {
        match v.as_f64() {
            Some(lp) if lp.is_finite() => top5.push((k.clone(), lp)),
            _ => all_finite = false,
        }
    }
    top5.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top1_lp = top5
        .first()
        .map(|(_, lp)| *lp)
        .context("empty top_logprobs[0]")?;
    Ok(ProbeOutcome {
        prompt_tokens,
        cached_tokens,
        top1_id,
        top1_lp,
        top5,
        all_finite,
    })
}

fn parse_qa_outcome(resp: &Value) -> Result<QaOutcome> {
    let prompt_tokens = resp["usage"]["prompt_tokens"]
        .as_u64()
        .context("missing usage.prompt_tokens")?;
    let cached_tokens = resp["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap_or(0);
    let choice = &resp["choices"][0];
    let ids_arr = choice["token_ids"]
        .as_array()
        .context("missing choices[0].token_ids")?;
    let mut token_ids = Vec::with_capacity(ids_arr.len());
    for v in ids_arr {
        token_ids.push(v.as_i64().context("non-integer token_id")?);
    }
    let answer = choice["message"]["content"]
        .as_str()
        .or_else(|| choice["text"].as_str())
        .unwrap_or_default()
        .trim()
        .to_string();
    Ok(QaOutcome {
        prompt_tokens,
        cached_tokens,
        token_ids,
        answer,
    })
}

fn check_hit(label: &str, kind: &str, got: u64, expected: u64, ge: bool, fails: &mut Vec<String>) {
    let ok = if ge { got >= expected } else { got == expected };
    if !ok {
        let op = if ge { ">=" } else { "=" };
        fails.push(format!(
            "{label}: expected {kind} cached_tokens{op}{expected}, got {got}"
        ));
    }
}

pub(crate) fn evaluate_same_chunk_exact(
    label: &str,
    cold: &ProbeOutcome,
    warm: &ProbeOutcome,
    expected_hit: u64,
    fails: &mut Vec<String>,
) -> f64 {
    check_hit(label, "cold", cold.cached_tokens, 0, false, fails);
    check_hit(
        label,
        "aligned warm",
        warm.cached_tokens,
        expected_hit,
        false,
        fails,
    );
    if !cold.all_finite || !warm.all_finite {
        fails.push(format!("{label}: non-finite logprob observed"));
    }
    if cold.top1_id != warm.top1_id {
        fails.push(format!(
            "{label}: same-chunk-grid top1 mismatch cold={} warm={}",
            cold.top1_id, warm.top1_id
        ));
    }
    let mut max_lp_diff = (warm.top1_lp - cold.top1_lp).abs();
    let n = cold.top5.len().min(warm.top5.len());
    for i in 0..n {
        if cold.top5[i].0 != warm.top5[i].0 {
            fails.push(format!(
                "{label}: same-chunk-grid top5[{i}] key mismatch {:?} vs {:?}",
                cold.top5[i].0, warm.top5[i].0
            ));
        }
        max_lp_diff = max_lp_diff.max((warm.top5[i].1 - cold.top5[i].1).abs());
    }
    if max_lp_diff > EXACT_TOL {
        fails.push(format!(
            "{label}: same-chunk-grid max |Δlp|={max_lp_diff:.6} > {EXACT_TOL}"
        ));
    }
    max_lp_diff
}

pub(crate) fn evaluate_real_domain_probe(
    name: &str,
    cold: Option<&ProbeOutcome>,
    warm: &ProbeOutcome,
    replay: &ProbeOutcome,
    max_lp_delta: f64,
    fails: &mut Vec<String>,
) -> Option<f64> {
    let lbl = format!("prefix/domain/{name}");
    check_hit(
        &lbl,
        "warm",
        warm.cached_tokens,
        EXPECTED_WARM_HIT,
        false,
        fails,
    );
    check_hit(
        &lbl,
        "replay",
        replay.cached_tokens,
        EXPECTED_REPLAY_REAL_HIT,
        true,
        fails,
    );
    if !warm.all_finite || !replay.all_finite {
        fails.push(format!("{lbl}: non-finite logprob"));
    }
    if replay.top1_id != warm.top1_id || (replay.top1_lp - warm.top1_lp).abs() > EXACT_TOL {
        fails.push(format!(
            "{lbl}: replay drift warm=({}, {:.6}) vs replay=({}, {:.6})",
            warm.top1_id, warm.top1_lp, replay.top1_id, replay.top1_lp
        ));
    }
    let cold = cold?;
    check_hit(&lbl, "cold", cold.cached_tokens, 0, false, fails);
    if !cold.all_finite {
        fails.push(format!("{lbl}: cold non-finite logprob"));
    }
    let delta = (warm.top1_lp - cold.top1_lp).abs();
    if cold.top1_id != warm.top1_id {
        fails.push(format!(
            "{lbl}: cold/warm top1 mismatch cold={} warm={} (|Δlp|={delta:.6})",
            cold.top1_id, warm.top1_id
        ));
    }
    if delta > max_lp_delta {
        fails.push(format!(
            "{lbl}: |Δlp|={delta:.6} exceeded normal-path bound {max_lp_delta:.6}"
        ));
    }
    Some(delta)
}

pub(crate) fn evaluate_qa_task(
    name: &str,
    cold: Option<&QaOutcome>,
    warm: &QaOutcome,
    replay: &QaOutcome,
    check_content: fn(&str) -> bool,
    fails: &mut Vec<String>,
) {
    let lbl = format!("prefix/qa/{name}");
    check_hit(
        &lbl,
        "warm",
        warm.cached_tokens,
        EXPECTED_WARM_HIT,
        false,
        fails,
    );
    check_hit(
        &lbl,
        "replay",
        replay.cached_tokens,
        EXPECTED_REPLAY_REAL_HIT,
        true,
        fails,
    );
    if warm.token_ids.is_empty() || warm.token_ids != replay.token_ids {
        fails.push(format!("{lbl}: warm vs replay token_ids mismatch"));
    }
    if !check_content(&warm.answer) {
        fails.push(format!(
            "{lbl}: warm answer failed content check: {:?}",
            warm.answer
        ));
    }
    if let Some(c) = cold {
        check_hit(&lbl, "cold", c.cached_tokens, 0, false, fails);
        if c.token_ids != warm.token_ids {
            fails.push(format!(
                "{lbl}: cold vs warm token_ids mismatch ({:?} vs {:?})",
                c.answer, warm.answer
            ));
        }
        if !check_content(&c.answer) {
            fails.push(format!(
                "{lbl}: cold answer failed content check: {:?}",
                c.answer
            ));
        }
    }
}

pub(crate) fn evaluate_synthetic_fixture(
    label: &str,
    fixture_sha256: &str,
    is_frozen_rsi0060: bool,
    cold: Option<&ProbeOutcome>,
    warm: &ProbeOutcome,
    replay: &ProbeOutcome,
    fails: &mut Vec<String>,
) -> Value {
    if is_frozen_rsi0060 && fixture_sha256 != FROZEN_RSI0060_INT8_SHA256 {
        fails.push(format!(
            "{label}: frozen RSI-0060 fixture SHA-256 mismatch: got {fixture_sha256}, expected {FROZEN_RSI0060_INT8_SHA256}"
        ));
    }
    check_hit(
        label,
        "warm",
        warm.cached_tokens,
        EXPECTED_WARM_HIT,
        false,
        fails,
    );
    check_hit(
        label,
        "replay",
        replay.cached_tokens,
        EXPECTED_REPLAY_SYNTH_HIT,
        false,
        fails,
    );
    if !warm.all_finite || !replay.all_finite {
        fails.push(format!("{label}: non-finite logprob on warm/replay"));
    }
    if replay.top1_id != warm.top1_id || (replay.top1_lp - warm.top1_lp).abs() > EXACT_TOL {
        fails.push(format!(
            "{label}: replay(1072) drifted from warm(1008): warm=({}, {:.6}) replay=({}, {:.6})",
            warm.top1_id, warm.top1_lp, replay.top1_id, replay.top1_lp
        ));
    }
    let cross_chunk = cold.map(|c| {
        check_hit(label, "cold", c.cached_tokens, 0, false, fails);
        if !c.all_finite {
            fails.push(format!("{label}: non-finite logprob on cold"));
        }
        if c.top1_id != warm.top1_id {
            fails.push(format!(
                "{label}: cross-chunk top1 flip cold={} warm={}",
                c.top1_id, warm.top1_id
            ));
        }
        let mut max_shared_delta = (warm.top1_lp - c.top1_lp).abs();
        for (ck, clp) in &c.top5 {
            if let Some((_, wlp)) = warm.top5.iter().find(|(wk, _)| wk == ck) {
                max_shared_delta = max_shared_delta.max((wlp - clp).abs());
            }
        }
        json!({
            "classification": "cross_chunk_frozen_fixture",
            "cold_id": c.top1_id,
            "warm_id": warm.top1_id,
            "same_top1": c.top1_id == warm.top1_id,
            "top1_lp_delta": (warm.top1_lp - c.top1_lp).abs(),
            "max_shared_lp_delta": max_shared_delta,
        })
    });
    json!({
        "label": label,
        "fixture_sha256": fixture_sha256,
        "is_frozen_rsi0060": is_frozen_rsi0060,
        "warm_cached": warm.cached_tokens,
        "replay_cached": replay.cached_tokens,
        "warm_id": warm.top1_id,
        "replay_eq": replay.top1_id == warm.top1_id,
        "cross_chunk_telemetry": cross_chunk,
    })
}

pub(crate) fn check_status_drain(label: &str, status: &Value, fails: &mut Vec<String>) {
    let running = status["requests"]["running"].as_u64().unwrap_or(u64::MAX);
    let waiting = status["requests"]["waiting"].as_u64().unwrap_or(u64::MAX);
    let free = status["kv"]["blocks_free"].as_u64();
    let total = status["kv"]["blocks_total"].as_u64();
    if running != 0 || waiting != 0 {
        fails.push(format!(
            "{label}: server did not drain (running={running}, waiting={waiting})"
        ));
    }
    if let (Some(f), Some(t)) = (free, total)
        && f != t
    {
        fails.push(format!(
            "{label}: KV block leak detected (blocks_free={f} != blocks_total={t})"
        ));
    }
}

async fn post_json(client: &reqwest::Client, url: &str, body: &Value) -> Result<Value> {
    client
        .post(url)
        .json(body)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await
        .context("invalid JSON response")
}

async fn build_exact_len_chat(
    client: &reqwest::Client,
    base: &str,
    model: &str,
    name: &str,
    idx: usize,
    instruction: &str,
    target_len: usize,
) -> Result<(Value, Vec<i64>)> {
    let mut body = String::new();
    for j in 1..=52usize {
        body.push_str(&format!(
            "audit {idx} zone {} station {j} records {} ok\n",
            (j * 31 + idx) % 99,
            (idx * 127 + j * 773) % 9999
        ));
    }
    let mut pad = 0usize;
    for _ in 0..8 {
        let padding = if pad == 0 {
            String::new()
        } else {
            format!("note:{}\n", " pad".repeat(pad))
        };
        let content = format!("{name}\n{body}{padding}End of audit log.\n{instruction}");
        let chat = json!({
            "model": model,
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": 64,
            "return_token_ids": true,
            "chat_template_kwargs": {"enable_thinking": false},
            "messages": [{"role": "user", "content": content}]
        });
        let tok = post_json(client, &format!("{base}/tokenize"), &chat).await?;
        let count = tok["count"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .context("missing tokenize.count")?;
        if count == target_len {
            let arr = tok["tokens"]
                .as_array()
                .context("missing tokenize.tokens")?;
            let mut ids = Vec::with_capacity(arr.len());
            for v in arr {
                ids.push(v.as_i64().context("non-integer token")?);
            }
            return Ok((chat, ids));
        }
        if count < target_len {
            pad = pad.saturating_add(target_len - count);
        } else {
            let over = count - target_len;
            ensure!(
                pad >= over,
                "prompt '{name}' already {count} tokens > target {target_len}"
            );
            pad -= over;
        }
    }
    anyhow::bail!("could not align '{name}' to exact {target_len} tokens")
}

async fn run_probe_completion(
    client: &reqwest::Client,
    base: &str,
    model: &str,
    prompt_ids: &[i64],
) -> Result<ProbeOutcome> {
    let req = json!({
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "seed": 42,
        "logprobs": 5,
        "return_token_ids": true,
    });
    let resp = post_json(client, &format!("{base}/v1/completions"), &req).await?;
    parse_probe_outcome(&resp)
}

async fn tokenize_prompt_ids(
    client: &reqwest::Client,
    base: &str,
    prompt: &str,
) -> Result<Vec<i64>> {
    let tok = post_json(
        client,
        &format!("{base}/tokenize"),
        &json!({"prompt": prompt}),
    )
    .await?;
    let ids: Vec<i64> = tok["tokens"]
        .as_array()
        .context("missing tokenize.tokens")?
        .iter()
        .filter_map(Value::as_i64)
        .collect();
    ensure!(!ids.is_empty(), "empty tokenization for {prompt:?}");
    Ok(ids)
}

async fn prime_prefix(
    client: &reqwest::Client,
    base: &str,
    model: &str,
    prefix_ids: &[i64],
) -> Result<()> {
    let req = json!({
        "model": model,
        "prompt": prefix_ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "seed": 42,
    });
    let _ = post_json(client, &format!("{base}/v1/completions"), &req).await?;
    Ok(())
}

pub(crate) fn summarize_real_lp_deltas(deltas: &[Option<f64>]) -> Option<f64> {
    deltas
        .iter()
        .copied()
        .flatten()
        .fold(None, |acc, d| Some(acc.map_or(d, |cur| cur.max(d))))
}

pub(crate) async fn run_prefix_numerical_contract(
    cfg: &PrefixContractConfig<'_>,
    fails: &mut Vec<String>,
) -> Result<Value> {
    ensure!(
        cfg.max_logprob_delta.is_finite() && cfg.max_logprob_delta > 0.0,
        "--max-prefix-logprob-delta must be positive and finite"
    );
    let warm_base = cfg.warm_base_url.trim_end_matches('/');
    let cold_base = cfg.cold_base_url.map(|u| u.trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()?;

    let domain_specs = [
        (
            "geo",
            "Name the capital city of Italy. Answer in one English word.",
        ),
        (
            "web",
            "What HTTP status code means Not Found? Give just the number.",
        ),
        ("sci", "Write the element symbol of sodium, no other words."),
        (
            "db",
            "Give the SQL keyword for removing duplicate rows in a SELECT statement.",
        ),
        (
            "lang",
            "Translate the word apple into Spanish. Give a single lowercase word.",
        ),
        (
            "math",
            "Calculate 19 times 24 plus 73. Answer with digits only.",
        ),
    ];
    let mut domain_rows = Vec::with_capacity(domain_specs.len());
    let mut real_lp_deltas = Vec::with_capacity(domain_specs.len());
    for (idx, (name, instr)) in domain_specs.iter().enumerate() {
        let (_, tokens) = build_exact_len_chat(
            &client,
            warm_base,
            cfg.model,
            name,
            idx + 1,
            instr,
            REAL_TARGET_LEN,
        )
        .await?;
        let cold = match cold_base {
            Some(cb) => Some(run_probe_completion(&client, cb, cfg.model, &tokens).await?),
            None => None,
        };
        prime_prefix(&client, warm_base, cfg.model, &tokens[..PRIME_PREFIX_LEN]).await?;
        let warm = run_probe_completion(&client, warm_base, cfg.model, &tokens).await?;
        let replay = run_probe_completion(&client, warm_base, cfg.model, &tokens).await?;
        let delta = evaluate_real_domain_probe(
            name,
            cold.as_ref(),
            &warm,
            &replay,
            cfg.max_logprob_delta,
            fails,
        );
        real_lp_deltas.push(delta);
        domain_rows.push(json!({
            "name": name,
            "cold_id": cold.as_ref().map(|c| c.top1_id),
            "warm_id": warm.top1_id,
            "warm_cached": warm.cached_tokens,
            "replay_cached": replay.cached_tokens,
            "lp_delta": delta,
        }));
    }

    let qa_specs: [QaSpec; 4] = [
        (
            "json",
            r#"Emit exactly this one line without a code fence or commentary. {"status":"ok","code":200,"tag":"COBALT-91"}"#,
            |s| s.contains("\"COBALT-91\"") && s.contains("200"),
        ),
        (
            "arithmetic",
            "Compute 19 times 24 plus 73. Reply ONLY with the final decimal number, without any explanation.",
            |s| s.trim() == "529",
        ),
        (
            "fact",
            "Copy exactly the identifier in brackets and omit the brackets. [ORION-7742]",
            |s| s.contains("ORION-7742"),
        ),
        (
            "query",
            "Write a SQL SELECT to count rows from orders where amount exceeds 100. Return SQL only.",
            |s| {
                let u = s.to_ascii_uppercase();
                u.contains("SELECT")
                    && u.contains("COUNT")
                    && u.contains("ORDERS")
                    && u.contains("100")
            },
        ),
    ];
    let mut qa_rows = Vec::with_capacity(qa_specs.len());
    for (idx, (name, instr, checker)) in qa_specs.iter().enumerate() {
        let (chat, tokens) = build_exact_len_chat(
            &client,
            warm_base,
            cfg.model,
            name,
            idx + 11,
            instr,
            REAL_TARGET_LEN,
        )
        .await?;
        let cold = match cold_base {
            Some(cb) => {
                let resp = post_json(&client, &format!("{cb}/v1/chat/completions"), &chat).await?;
                Some(parse_qa_outcome(&resp)?)
            }
            None => None,
        };
        prime_prefix(&client, warm_base, cfg.model, &tokens[..PRIME_PREFIX_LEN]).await?;
        let warm_resp =
            post_json(&client, &format!("{warm_base}/v1/chat/completions"), &chat).await?;
        let warm = parse_qa_outcome(&warm_resp)?;
        let replay_resp =
            post_json(&client, &format!("{warm_base}/v1/chat/completions"), &chat).await?;
        let replay = parse_qa_outcome(&replay_resp)?;
        evaluate_qa_task(name, cold.as_ref(), &warm, &replay, *checker, fails);
        qa_rows.push(json!({
            "name": name,
            "warm_cached": warm.cached_tokens,
            "replay_cached": replay.cached_tokens,
            "same_ids": cold.as_ref().map(|c| c.token_ids == warm.token_ids),
            "answer": warm.answer,
        }));
    }

    // Frozen RSI-0060 1077-token fixture (`sha256 = d0999090...` on Qwen tokenizers):
    // gates exact SHA-256, cross-chunk top-1 agreement (`0` vs `1008`), replay (`1072`),
    // and same-chunk-grid exactness (`0` vs `1024`).
    let seed = tokenize_prompt_ids(
        &client,
        warm_base,
        "The quick brown fox jumps over the lazy dog. ",
    )
    .await?;
    let pre_cross_ids = tokenize_prompt_ids(&client, warm_base, "Sample 3 context: ").await?;
    let (synth_cross, is_frozen_rsi0060) = build_frozen_rsi0060_fixture(&pre_cross_ids, &seed);
    let synth_cross_sha = sha256_compact_i64_line(&synth_cross);
    let synth_cold = match cold_base {
        Some(cb) => Some(run_probe_completion(&client, cb, cfg.model, &synth_cross).await?),
        None => None,
    };
    prime_prefix(
        &client,
        warm_base,
        cfg.model,
        &synth_cross[..PRIME_PREFIX_LEN],
    )
    .await?;
    let synth_warm = run_probe_completion(&client, warm_base, cfg.model, &synth_cross).await?;
    let synth_replay = run_probe_completion(&client, warm_base, cfg.model, &synth_cross).await?;
    let synth_report = evaluate_synthetic_fixture(
        "prefix/synthetic/rsi0060_frozen_1008",
        &synth_cross_sha,
        is_frozen_rsi0060,
        synth_cold.as_ref(),
        &synth_warm,
        &synth_replay,
        fails,
    );

    let same_chunk_report = if let Some(cb) = cold_base {
        let pre_aligned_ids =
            tokenize_prompt_ids(&client, warm_base, "Sample 31 context: ").await?;
        let (synth_aligned, _) = build_frozen_rsi0060_fixture(&pre_aligned_ids, &seed);
        let synth_aligned_sha = sha256_compact_i64_line(&synth_aligned);
        let aligned_cold = run_probe_completion(&client, cb, cfg.model, &synth_aligned).await?;
        prime_prefix(&client, warm_base, cfg.model, &synth_aligned[..1040]).await?;
        let aligned_warm =
            run_probe_completion(&client, warm_base, cfg.model, &synth_aligned).await?;
        let max_diff = evaluate_same_chunk_exact(
            "prefix/same_chunk_grid/1024_sample31",
            &aligned_cold,
            &aligned_warm,
            EXPECTED_ALIGNED_HIT,
            fails,
        );
        Some(json!({
            "fixture_sha256": synth_aligned_sha,
            "cold_id": aligned_cold.top1_id,
            "warm_id": aligned_warm.top1_id,
            "warm_cached": aligned_warm.cached_tokens,
            "max_top5_lp_diff": max_diff,
        }))
    } else {
        None
    };

    for (label, url) in [
        Some(("prefix/warm_server", warm_base)),
        cold_base.map(|cb| ("prefix/cold_server", cb)),
    ]
    .into_iter()
    .flatten()
    {
        let st: Value = client
            .get(format!("{url}/v1/1cat/status"))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        check_status_drain(label, &st, fails);
    }

    let max_real_lp_delta = summarize_real_lp_deltas(&real_lp_deltas);
    let cold_warm_comparison = if cold_base.is_some() {
        "measured"
    } else {
        "unmeasured_no_cold_server"
    };

    Ok(json!({
        "paired_cold_server": cold_base.is_some(),
        "cold_warm_comparison": cold_warm_comparison,
        "max_allowed_real_lp_delta": cfg.max_logprob_delta,
        "observed_max_real_lp_delta": max_real_lp_delta,
        "real_domains": domain_rows,
        "real_qa": qa_rows,
        "same_chunk_grid_exact": same_chunk_report,
        "synthetic_fixture": synth_report,
    }))
}

#[cfg(test)]
#[path = "verify_prefix_tests.rs"]
mod tests;
