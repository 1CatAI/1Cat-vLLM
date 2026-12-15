// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust Real-Silicon Golden Matrix CI Gate (`onecat verify`).
//
// HTTP mode tests final answers and end-to-end output rate. Local bench mode
// measures decode throughput and compares greedy tokens when a baseline is supplied.

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

#[derive(Debug, Clone)]
pub(crate) struct VerifyArgs {
    pub(crate) binary: Option<PathBuf>,
    pub(crate) models_root: Option<PathBuf>,
    pub(crate) packs_root: Option<PathBuf>,
    pub(crate) base_url: Option<String>,
    pub(crate) cold_base_url: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) baseline_json: Option<PathBuf>,
    pub(crate) max_regression_pct: f64,
    pub(crate) max_ready_s: f64,
    pub(crate) min_sm_mhz: i32,
    pub(crate) tp: Option<usize>,
    pub(crate) skip_hw_check: bool,
    pub(crate) no_spec_dynamic: bool,
    pub(crate) prefix_contract: bool,
    pub(crate) max_prefix_logprob_delta: f64,
    pub(crate) json_out: Option<PathBuf>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GpuHygieneRow {
    pub(crate) index: i32,
    pub(crate) name: String,
    pub(crate) sm_mhz: i32,
    pub(crate) ecc: Option<u64>,
    pub(crate) mem_used_mib: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BenchMetricRow {
    pub(crate) prefill_len: usize,
    pub(crate) ttft_ms: f64,
    pub(crate) prefill_tps: f64,
    pub(crate) tpot_ms: f64,
    pub(crate) decode_tps: f64,
    pub(crate) ms_per_round: Option<f64>,
    pub(crate) avg_accept_len: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ParsedBenchReport {
    pub(crate) ready_s: Option<f64>,
    pub(crate) token_prefix: Vec<i32>,
    pub(crate) rows: Vec<BenchMetricRow>,
}

#[derive(Debug, Clone)]
pub(crate) struct BenchGateThresholds {
    pub(crate) expected_token_prefix: Vec<i32>,
    pub(crate) max_ready_s: f64,
    pub(crate) min_decode_tps: Option<f64>,
    pub(crate) max_ms_per_round: Option<f64>,
    pub(crate) max_regression_pct: f64,
}

pub(crate) fn parse_nvidia_smi_csv(
    csv: &str,
    min_sm_mhz: i32,
) -> (Vec<GpuHygieneRow>, Vec<String>) {
    let mut gpus = Vec::new();
    let mut violations = Vec::new();
    for line in csv.lines().filter(|l| !l.trim().is_empty()) {
        let p: Vec<&str> = line.split(',').map(str::trim).collect();
        if p.len() != 5 {
            violations.push(format!("Malformed nvidia-smi record: {line}"));
            continue;
        }
        let (Ok(index), Ok(sm_mhz), Ok(mem_used_mib)) = (p[0].parse(), p[2].parse(), p[4].parse())
        else {
            violations.push(format!("Invalid nvidia-smi counters: {line}"));
            continue;
        };
        let ecc = p[3].parse::<u64>().ok();
        match ecc {
            Some(0) => (),
            Some(n) => violations.push(format!("GPU {index} uncorrected ECC errors = {n}")),
            None => violations.push(format!("GPU {index} uncorrected ECC count unavailable")),
        }
        if sm_mhz < min_sm_mhz {
            violations.push(format!(
                "GPU {index} SM clock {sm_mhz} MHz < {min_sm_mhz} MHz"
            ));
        }
        gpus.push(GpuHygieneRow {
            index,
            name: p[1].to_string(),
            sm_mhz,
            ecc,
            mem_used_mib,
        });
    }
    if gpus.is_empty() {
        violations.push("No GPU records found".into());
    }
    (gpus, violations)
}

fn check_hardware_hygiene(min_sm_mhz: i32) -> Result<(Value, Vec<String>)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,clocks.sm,ecc.errors.uncorrected.volatile.total,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .context("failed to execute nvidia-smi")?;
    if !out.status.success() {
        bail!(
            "nvidia-smi exited with {}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    let (gpus, violations) =
        parse_nvidia_smi_csv(&String::from_utf8_lossy(&out.stdout), min_sm_mhz);
    let gpu_vals: Vec<Value> = gpus
        .iter()
        .map(|g| json!({"index": g.index, "name": g.name, "sm_mhz": g.sm_mhz, "ecc": g.ecc, "mem_used_mib": g.mem_used_mib}))
        .collect();
    Ok((
        json!({"gpus": gpu_vals, "violations": violations, "ok": violations.is_empty()}),
        violations,
    ))
}

pub(crate) fn parse_bench_output(stdout: &str) -> ParsedBenchReport {
    let mut report = ParsedBenchReport::default();
    for line in stdout.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("total_ready_s") {
            if let Some(num) = rest
                .split(':')
                .nth(1)
                .and_then(|s| s.split_whitespace().next())
            {
                report.ready_s = num.parse::<f64>().ok();
            }
            continue;
        }
        if let Some(rest) = t.strip_prefix("Tokens") {
            if let (Some(l), Some(r)) = (rest.find('['), rest.rfind(']'))
                && r > l
            {
                report.token_prefix = serde_json::from_str(&rest[l..=r]).unwrap_or_default();
            }
            continue;
        }
        let c: Vec<&str> = t.split_whitespace().collect();
        if c.len() >= 5
            && let (Ok(plen), Ok(ttft), Ok(ptps), Ok(tpot), Ok(dtps)) = (
                c[0].parse(),
                c[1].parse(),
                c[2].parse(),
                c[3].parse(),
                c[4].parse(),
            )
        {
            report.rows.push(BenchMetricRow {
                prefill_len: plen,
                ttft_ms: ttft,
                prefill_tps: ptps,
                tpot_ms: tpot,
                decode_tps: dtps,
                ms_per_round: c.get(5).and_then(|s| s.parse().ok()),
                avg_accept_len: c.get(6).and_then(|s| s.parse().ok()),
            });
        }
    }
    report
}

pub(crate) fn evaluate_bench_gates(
    label: &str,
    parsed: &ParsedBenchReport,
    thr: &BenchGateThresholds,
) -> Vec<String> {
    let mut fails = Vec::new();
    if !parsed.ready_s.is_some_and(|v| v.is_finite() && v > 0.0) {
        fails.push(format!("{label}: missing or invalid total_ready_s"));
    } else if let Some(ready_s) = parsed.ready_s
        && ready_s > thr.max_ready_s
    {
        fails.push(format!(
            "{label}: ready time {ready_s:.2}s > budget {:.2}s",
            thr.max_ready_s
        ));
    }
    if parsed.token_prefix.is_empty() || parsed.token_prefix.iter().any(|&id| id < 0) {
        fails.push(format!("{label}: missing or invalid greedy token IDs"));
    } else if !thr.expected_token_prefix.is_empty() {
        let want = thr.expected_token_prefix.len();
        if parsed.token_prefix.len() < want
            || parsed.token_prefix[..want] != thr.expected_token_prefix[..]
        {
            fails.push(format!(
                "{label}: determinism prefix mismatch: expected {:?}, got {:?}",
                thr.expected_token_prefix,
                &parsed.token_prefix[..parsed.token_prefix.len().min(want)]
            ));
        }
    }
    let floor = 1.0 - (thr.max_regression_pct / 100.0);
    let ceil = 1.0 + (thr.max_regression_pct / 100.0);
    if parsed.rows.is_empty() {
        fails.push(format!("{label}: no benchmark throughput rows parsed"));
    }
    for row in &parsed.rows {
        if row.prefill_len != 1024
            || [row.ttft_ms, row.prefill_tps, row.tpot_ms, row.decode_tps]
                .iter()
                .any(|&v| !v.is_finite() || v <= 0.0)
        {
            fails.push(format!(
                "{label}: invalid 1024-token benchmark metrics: {row:?}"
            ));
            continue;
        }
        if let Some(base_tps) = thr.min_decode_tps
            && row.decode_tps < base_tps * floor
        {
            fails.push(format!(
                "{label}: decode speed regression {:.1} < {:.1} * {floor:.3}",
                row.decode_tps, base_tps
            ));
        }
        if let Some(base_ms) = thr.max_ms_per_round {
            match row.ms_per_round {
                Some(ms) if ms.is_finite() && ms > 0.0 && ms <= base_ms * ceil => (),
                Some(ms) => fails.push(format!(
                    "{label}: invalid or regressed ms/round {ms:.2}, baseline {base_ms:.2}"
                )),
                None => fails.push(format!("{label}: missing ms/round")),
            }
        }
    }
    fails
}

fn positive(value: &Value) -> Option<f64> {
    value.as_f64().filter(|v| v.is_finite() && *v > 0.0)
}

fn check_health(health: &Value, model: &str, budget: f64) -> Result<()> {
    ensure!(
        health["status"] == "ok" && health["ready"] != false,
        "unhealthy server: {health}"
    );
    ensure!(
        health["model"] == model,
        "expected model {model}, server reports {}",
        health["model"]
    );
    let ready = positive(&health["ready_secs"]).context("missing or invalid health.ready_secs")?;
    ensure!(
        ready <= budget,
        "ready time {ready:.2}s exceeded budget {budget:.2}s"
    );
    Ok(())
}

fn check_answer(resp: &Value, model: &str, expected: &Value) -> Result<()> {
    ensure!(
        resp["model"] == model,
        "response model differs from {model}"
    );
    let choice = &resp["choices"][0];
    ensure!(
        choice["finish_reason"] == "stop",
        "incomplete answer, finish_reason={}",
        choice["finish_reason"]
    );
    for name in ["prompt_tokens", "completion_tokens"] {
        ensure!(
            resp["usage"][name].as_u64().is_some_and(|n| n > 0),
            "missing or invalid usage.{name}"
        );
    }
    let text = choice["message"]["content"]
        .as_str()
        .context("missing final answer")?
        .trim();
    let text = text
        .strip_prefix("```json")
        .or_else(|| text.strip_prefix("```"))
        .and_then(|body| body.strip_suffix("```"))
        .unwrap_or(text);
    let answer: Value = serde_json::from_str(text).context("expected a JSON answer")?;
    ensure!(answer == *expected, "answer differs from {expected}");
    Ok(())
}

async fn run_http_golden_suite(
    base_url: &str,
    model: &str,
    budget: f64,
    fails: &mut Vec<String>,
) -> Result<Value> {
    let base = base_url.trim_end_matches('/');
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(180))
        .build()?;
    let health: Value = client
        .get(format!("{base}/health"))
        .timeout(Duration::from_secs(10))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    if let Err(err) = check_health(&health, model, budget) {
        fails.push(format!("{err:#}"));
    }
    let filler = "The quick brown fox jumps over the lazy dog. ".repeat(205);
    let code = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .subsec_nanos()
        % 900_000
        + 100_000;
    let niah = format!(
        "{filler}The archive access number is {code}. {filler}What is the archive access number? Return only the integer."
    );
    // Evaluate a concrete algorithm trace without executing untrusted generated code.
    let cases = [
        (
            "math_chicken_rabbit",
            "A farm has chickens and rabbits, 35 heads and 94 legs. Return only a JSON object with integer fields chickens and rabbits.",
            json!({"chickens":23,"rabbits":12}),
        ),
        (
            "code_binary_search",
            "binary_search(arr, x) returns the zero-based index of x or -1 if absent. For arr=[2,5,9,14,21], evaluate it for x in [2,9,21,4,25]. Return only the JSON array of five results.",
            json!([0, 2, 4, -1, -1]),
        ),
        (
            "zh_kv_cache",
            "自回归推理的 KV Cache 会复用历史词元的哪些张量？A 查询向量，B 键向量，C 值向量，D 输出概率。仅输出按字母排序的选项字母组成的 JSON 字符串数组。",
            json!(["B", "C"]),
        ),
        ("niah_4k", niah.as_str(), json!(code)),
    ];
    let mut results = Vec::with_capacity(cases.len());
    let mut all_ok = true;
    for (name, prompt, expected) in cases {
        let t0 = Instant::now();
        let resp: Value = client.post(format!("{base}/v1/chat/completions")).json(&json!({
            "model":model, "messages":[{"role":"user","content":prompt}],
            "temperature":0.0, "max_tokens":256, "chat_template_kwargs":{"enable_thinking":false}
        })).send().await?.error_for_status()?.json().await?;
        let dt = t0.elapsed().as_secs_f64();
        let check = check_answer(&resp, model, &expected);
        let passed = check.is_ok();
        all_ok &= passed;
        let ptoks = resp["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
        let ctoks = resp["usage"]["completion_tokens"].as_u64().unwrap_or(0);
        let rate = ctoks as f64 / dt;
        let preview: String = resp["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or_default()
            .chars()
            .take(160)
            .collect();
        let reason = check.err().map(|e| e.to_string());
        let status = reason
            .as_deref()
            .map_or_else(|| "PASS".to_owned(), |why| format!("FAIL ({why})"));
        println!(
            "[golden-ci] {name} | {status} | p={ptoks} c={ctoks} | {rate:.1} output tok/s (end-to-end) | {preview:?}"
        );
        results.push(json!({"name": name, "passed": passed, "error": reason, "dt_s": dt, "prompt_tokens": ptoks,
            "completion_tokens": ctoks, "output_tps": rate, "preview": preview}));
    }
    Ok(json!({"health": health, "cases": results, "all_quality_passed": all_ok}))
}

fn check_http_baseline(suite: &Value, base: &Value, max_reg_pct: f64, fails: &mut Vec<String>) {
    let floor = 1.0 - max_reg_pct / 100.0;
    let (Some(prompts), Some(cases)) = (base["prompts"].as_array(), suite["cases"].as_array())
    else {
        fails.push("HTTP baseline needs a prompts array with name and tps".into());
        return;
    };
    if cases.is_empty() {
        fails.push("No HTTP results to compare".into());
    }
    for c in cases {
        let name = c["name"].as_str().unwrap_or_default();
        let short = name.split('_').next().unwrap_or_default();
        let mut matching = prompts
            .iter()
            .filter(|p| p["name"] == short || p["name"] == name);
        let baseline = matching.next().and_then(|p| positive(&p["tps"]));
        let actual = positive(&c["output_tps"]);
        match (actual, baseline, matching.next()) {
            (Some(rate), Some(target), None) if rate >= target * floor => (),
            (Some(rate), Some(target), None) => fails.push(format!(
                "{name}: output rate {rate:.1} below {target:.1} * {floor:.3}"
            )),
            _ => fails.push(format!(
                "{name}: missing, invalid or duplicate measurement or baseline"
            )),
        }
    }
}

fn bench_thresholds(args: &VerifyArgs, base: Option<&Value>) -> Result<BenchGateThresholds> {
    let mut thr = BenchGateThresholds {
        expected_token_prefix: Vec::new(),
        max_ready_s: args.max_ready_s,
        min_decode_tps: None,
        max_ms_per_round: None,
        max_regression_pct: args.max_regression_pct,
    };
    if let Some(base) = base {
        thr.expected_token_prefix =
            serde_json::from_value(base["expected_token_prefix"].clone())
                .context("bench baseline requires expected_token_prefix (an array of token IDs)")?;
        ensure!(
            (1..=16).contains(&thr.expected_token_prefix.len())
                && thr.expected_token_prefix.iter().all(|&n| n >= 0),
            "expected_token_prefix must have 1 to 16 non-negative token IDs"
        );
        thr.min_decode_tps = Some(
            positive(&base["decode_tps"]).context("bench baseline needs a positive decode_tps")?,
        );
        if let Some(limit) = base.get("ms_per_round") {
            thr.max_ms_per_round = Some(positive(limit).context("ms_per_round must be positive")?);
        }
    }
    Ok(thr)
}

fn run_bench_matrix(
    args: &VerifyArgs,
    base: Option<&Value>,
    fails: &mut Vec<String>,
) -> Result<Value> {
    let thr = bench_thresholds(args, base)?;
    let bin = match &args.binary {
        Some(p) => p.clone(),
        None => std::env::current_exe().context("failed to determine current onecat binary")?,
    };
    let name = args
        .model
        .as_deref()
        .context("--model is required for a local benchmark")?;
    let model_path = args
        .models_root
        .as_ref()
        .map_or_else(|| PathBuf::from(name), |r| r.join(name));
    let mut cmd = Command::new(&bin);
    cmd.args(["bench", "--model"]).arg(&model_path).args([
        "--prefill-lens",
        "1024",
        "--decode-steps",
        "64",
    ]);
    if args.no_spec_dynamic {
        cmd.arg("--no-spec-dynamic");
    }
    if let Some(tp) = args.tp {
        cmd.arg("--tp").arg(tp.to_string());
    }
    if let Some(p) = args.packs_root.as_ref().map(|r| r.join(name)) {
        ensure!(p.is_dir(), "missing pack directory {}", p.display());
        cmd.arg("--pack-dir").arg(p);
    }
    let out = cmd
        .output()
        .with_context(|| format!("failed to launch '{}'", bin.display()))?;
    if !out.status.success() {
        fails.push(format!(
            "bench failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let parsed = parse_bench_output(&String::from_utf8_lossy(&out.stdout));
    fails.extend(evaluate_bench_gates(name, &parsed, &thr));
    let rows: Vec<Value> = parsed.rows.iter().map(|r| json!({"prefill_len": r.prefill_len, "ttft_ms": r.ttft_ms, "prefill_tps": r.prefill_tps, "tpot_ms": r.tpot_ms, "decode_tps": r.decode_tps, "ms_per_round": r.ms_per_round, "avg_accept_len": r.avg_accept_len})).collect();
    Ok(
        json!({"binary": bin.display().to_string(), "model": model_path.display().to_string(), "no_spec_dynamic":args.no_spec_dynamic, "tp":args.tp, "ready_s": parsed.ready_s, "token_prefix": parsed.token_prefix, "rows": rows}),
    )
}

async fn verify(
    args: &VerifyArgs,
    report: &mut serde_json::Map<String, Value>,
    fails: &mut Vec<String>,
) -> Result<()> {
    ensure!(
        (0.0..100.0).contains(&args.max_regression_pct),
        "--max-regression-pct must be in [0, 100)"
    );
    ensure!(
        args.max_ready_s.is_finite() && args.max_ready_s > 0.0,
        "--max-ready-s must be positive and finite"
    );
    let baseline: Option<Value> = args
        .baseline_json
        .as_ref()
        .map(|path| {
            let bytes = fs::read(path)
                .with_context(|| format!("cannot read baseline {}", path.display()))?;
            serde_json::from_slice(&bytes)
                .with_context(|| format!("invalid baseline {}", path.display()))
        })
        .transpose()?;
    if !args.skip_hw_check {
        let (hw, hw_fails) = check_hardware_hygiene(args.min_sm_mhz)?;
        report.insert("hardware".into(), hw);
        fails.extend(hw_fails);
    }
    if let Some(ref base_url) = args.base_url {
        let model = args
            .model
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--model is required with --base-url"))?;
        if args.prefix_contract {
            let prefix = crate::verify_prefix::run_prefix_numerical_contract(
                &crate::verify_prefix::PrefixContractConfig {
                    warm_base_url: base_url,
                    cold_base_url: args.cold_base_url.as_deref(),
                    model,
                    max_logprob_delta: args.max_prefix_logprob_delta,
                },
                fails,
            )
            .await?;
            report.insert("prefix_contract".into(), prefix);
        } else {
            let suite = run_http_golden_suite(base_url, model, args.max_ready_s, fails).await?;
            if !suite["all_quality_passed"].as_bool().unwrap_or(false) {
                fails.push("One or more golden quality cases FAILED".into());
            }
            if let Some(base) = baseline.as_ref() {
                check_http_baseline(&suite, base, args.max_regression_pct, fails);
            }
            report.insert("suite".into(), suite);
        }
    } else {
        report.insert(
            "bench".into(),
            run_bench_matrix(args, baseline.as_ref(), fails)?,
        );
    }
    Ok(())
}

pub(crate) async fn run_verify(args: VerifyArgs) -> Result<()> {
    let mut report = serde_json::Map::new();
    let mut fails = Vec::new();
    let mode = if args.base_url.is_some() {
        "http"
    } else {
        "bench"
    };
    let scope = if args.baseline_json.is_some() {
        "baseline"
    } else {
        "smoke (no regression baseline)"
    };
    report.insert("mode".into(), json!(mode));
    report.insert("scope".into(), json!(scope));
    report.insert("hardware_skipped".into(), json!(args.skip_hw_check));
    if let Err(err) = verify(&args, &mut report, &mut fails).await {
        fails.push(format!("{err:#}"));
    }
    report.insert("passed".into(), json!(fails.is_empty()));
    report.insert("failures".into(), json!(fails));
    if let Some(ref out) = args.json_out {
        if let Some(p) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(p)?;
        }
        fs::write(out, serde_json::to_string_pretty(&Value::Object(report))?)?;
    }
    if !fails.is_empty() {
        eprintln!("[golden-ci] RED CARD — FAILED:");
        for f in &fails {
            eprintln!("  - {f}");
        }
        bail!("Golden Matrix CI failed with {} violation(s)", fails.len());
    }
    println!(
        "[golden-ci] PASS {mode} {scope}, hardware_skipped={}",
        args.skip_hw_check
    );
    Ok(())
}

#[cfg(test)]
mod tests {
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
            check_http_baseline(&suite, &base, 3.0, &mut fails);
            assert_eq!(fails.len(), 1);
        }
    }
}
