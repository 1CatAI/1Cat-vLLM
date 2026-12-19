// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Startup breakdown, prefill/decode throughput & determinism benchmark (`onecat bench`).

use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use onecat_engine::{
    FinishReason, GenerationHandle, OnecatEngine, SamplingParams, SpecGpuTimingSummary,
    SpecSteadySummary, TokenOutput,
};
use onecat_plan::{EngineConfig, SchedulerPolicyConfig};

use crate::bench_report::{
    compute_stream_overlap, format_bench_concurrency_line, format_bench_spec_line,
    format_bench_spec_tag, format_decode_breakdown_line, format_kv_startup_lines,
    format_mtp_summary_line, format_spec_detail_line, format_spec_gpu_steady_line,
    format_spec_gpu_timing_line, format_spec_steady_line, format_stream_concurrency_line,
};
use crate::cli_args::BenchPrefixMode;

pub(crate) struct BenchOptions<'a> {
    pub(crate) prefill_lens: &'a [usize],
    pub(crate) decode_steps: usize,
    pub(crate) concurrency: usize,
    pub(crate) max_concurrency_explicit: bool,
    pub(crate) prompt: &'a str,
    pub(crate) bench_sampling: SamplingParams,
    pub(crate) prefix_mode: BenchPrefixMode,
    pub(crate) spec_gpu_timing: bool,
    pub(crate) spec_suffix: bool,
    pub(crate) scheduler_policy: SchedulerPolicyConfig,
}

/// Derives a deterministic per-stream sampling seed from the configured benchmark seed.
#[inline]
fn derive_stream_seed(base_seed: u64, stream_idx: usize) -> u64 {
    base_seed.wrapping_add(stream_idx as u64)
}

const WARMUP_MAX_ATTEMPTS: usize = 3;
const WARMUP_DECODE_STEPS: usize = 12;

fn check_token(phase: &str, stream_idx: usize, tok: &TokenOutput) -> Result<()> {
    ensure!(
        tok.token_id >= 0
            && tok.finish_reason != Some(FinishReason::Cancelled)
            && !tok.finish_reason.is_some_and(FinishReason::is_error),
        "benchmark {phase} stream[{stream_idx}] interrupted after {} tokens (prompt={}, finish={:?}). Check KV capacity, context and concurrency",
        tok.completion_tokens,
        tok.prompt_tokens,
        tok.finish_reason
    );
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct WarmupStreamOutcome {
    pub(super) stream_idx: usize,
    pub(super) generated: usize,
    pub(super) finish_reason: Option<FinishReason>,
}

fn warmup_prompt_len(attempt: usize) -> usize {
    const LENS: [usize; WARMUP_MAX_ATTEMPTS] = [64, 128, 256];
    LENS[attempt.min(LENS.len() - 1)]
}

async fn run_warmup_stream(
    stream_idx: usize,
    mut stream: GenerationHandle,
) -> Result<WarmupStreamOutcome> {
    let mut tok = stream
        .next_token()
        .await
        .with_context(|| format!("warmup stream[{stream_idx}] ended before the first token"))?;
    check_token("warmup", stream_idx, &tok)?;
    let mut generated = 1usize;
    while tok.finish_reason.is_none() {
        tok = stream.next_token().await.with_context(|| {
            format!("warmup stream[{stream_idx}] ended without a finish reason")
        })?;
        check_token("warmup", stream_idx, &tok)?;
        generated += 1;
    }
    Ok(WarmupStreamOutcome {
        stream_idx,
        generated,
        finish_reason: tok.finish_reason,
    })
}

fn format_warmup_summary(
    attempt: usize,
    max_attempts: usize,
    outcomes: &[WarmupStreamOutcome],
) -> String {
    let total = outcomes.len();
    let multi_step = outcomes.iter().filter(|o| o.generated >= 2).count();
    let gen_min = outcomes.iter().map(|o| o.generated).min().unwrap_or(0);
    let gen_max = outcomes.iter().map(|o| o.generated).max().unwrap_or(0);
    let mut early: Vec<String> = outcomes
        .iter()
        .filter(|o| o.generated < 2)
        .map(|o| format!("s{}={}({:?})", o.stream_idx, o.generated, o.finish_reason))
        .collect();
    early.sort();
    if early.is_empty() {
        format!(
            "  -> warmup attempt={attempt}/{max_attempts} streams={total} multi_step={multi_step}/{total} generated={gen_min}..={gen_max}"
        )
    } else {
        format!(
            "  -> warmup attempt={attempt}/{max_attempts} streams={total} multi_step={multi_step}/{total} generated={gen_min}..={gen_max} early_stop=[{}]",
            early.join(", ")
        )
    }
}

#[derive(Debug)]
struct StreamTiming {
    stream_idx: usize,
    first: Instant,
    last: Instant,
    decoded: usize,
    prompt_tokens: usize,
    cached_tokens: usize,
    finish_reason: Option<FinishReason>,
}

async fn time_stream_indexed(
    plen: usize,
    stream_idx: usize,
    expected_tokens: usize,
    mut stream: GenerationHandle,
) -> Result<StreamTiming> {
    let phase = format!("tier plen={plen}");
    let mut tok = stream.next_token().await.with_context(|| {
        format!("benchmark {phase} stream[{stream_idx}] ended before the first token")
    })?;
    let first = Instant::now();
    check_token(&phase, stream_idx, &tok)?;
    let prompt_tokens = tok.prompt_tokens;
    let mut cached_tokens = tok.cached_tokens.min(prompt_tokens);
    let mut decoded = 0;
    while tok.finish_reason.is_none() {
        tok = stream.next_token().await.with_context(|| {
            format!("benchmark {phase} stream[{stream_idx}] ended without a finish reason")
        })?;
        check_token(&phase, stream_idx, &tok)?;
        cached_tokens = cached_tokens.max(tok.cached_tokens.min(prompt_tokens));
        decoded += 1;
    }
    ensure!(
        decoded > 0,
        "benchmark {phase} stream[{stream_idx}] ended at the first token (generated=1/{expected_tokens}, finish={:?}); cannot measure decode speed (non-comparable)",
        tok.finish_reason
    );
    Ok(StreamTiming {
        stream_idx,
        first,
        last: Instant::now(),
        decoded,
        prompt_tokens,
        cached_tokens,
        finish_reason: tok.finish_reason,
    })
}

#[cfg(test)]
async fn time_stream(stream: GenerationHandle) -> Result<StreamTiming> {
    time_stream_indexed(0, 0, 2, stream).await
}

fn format_early_stop_warning(
    plen: usize,
    expected_tokens: usize,
    timings: &[StreamTiming],
) -> Option<String> {
    if expected_tokens <= 1 {
        return None;
    }
    let mut short: Vec<(usize, usize, Option<FinishReason>)> = timings
        .iter()
        .filter_map(|t| {
            let generated = t.decoded + 1;
            (generated < expected_tokens).then_some((t.stream_idx, generated, t.finish_reason))
        })
        .collect();
    if short.is_empty() {
        return None;
    }
    short.sort_by_key(|(idx, _, _)| *idx);
    let detail: Vec<String> = short
        .iter()
        .map(|(idx, generated, fr)| {
            format!("stream[{idx}]:generated={generated}/{expected_tokens},finish={fr:?}")
        })
        .collect();
    Some(format!(
        "  -> [NON-COMPARABLE] tier plen={plen}: early stop on {}/{} streams (expected={expected_tokens}): {}",
        short.len(),
        timings.len(),
        detail.join("; ")
    ))
}

#[derive(Debug, Clone, PartialEq)]
struct PrefillMetrics {
    logical_tokens: usize,
    cached_tokens: usize,
    new_prefill_tokens: usize,
    cache_hit_ratio: f64,
    actual_prefill_tps: f64,
    logical_input_tps: f64,
}

fn compute_prefill_metrics(streams: &[StreamTiming], ttft_s: f64) -> Result<PrefillMetrics> {
    ensure!(
        !streams.is_empty() && ttft_s.is_finite() && ttft_s > 0.0,
        "empty benchmark interval"
    );
    let logical_tokens: usize = streams.iter().map(|s| s.prompt_tokens).sum();
    let cached_tokens: usize = streams
        .iter()
        .map(|s| s.cached_tokens.min(s.prompt_tokens))
        .sum();
    let new_prefill_tokens = logical_tokens.saturating_sub(cached_tokens);
    let cache_hit_ratio = if logical_tokens > 0 {
        cached_tokens as f64 / logical_tokens as f64
    } else {
        0.0
    };
    Ok(PrefillMetrics {
        logical_tokens,
        cached_tokens,
        new_prefill_tokens,
        cache_hit_ratio,
        actual_prefill_tps: new_prefill_tokens as f64 / ttft_s,
        logical_input_tps: logical_tokens as f64 / ttft_s,
    })
}

/// Builds the prompt prefix header for one `(tier_idx, plen, stream_idx)` benchmark stream.
///
/// - `BenchPrefixMode::Cold` prepends a short unique `@<tier>:<stream>:<len> ` header so
///   block 0 differs across every tier (including duplicate, ascending, and descending lengths)
///   and across every concurrent stream, preventing accidental cross-tier KV reuse.
/// - `BenchPrefixMode::Warm` reuses a deterministic per-stream prefix across tiers so prefix
///   cache reuse can be measured explicitly.
fn build_prefix_header(
    mode: BenchPrefixMode,
    tier_idx: usize,
    plen: usize,
    stream_idx: usize,
    concurrency: usize,
) -> Option<String> {
    match mode {
        BenchPrefixMode::Cold => Some(format!("@{tier_idx}:{stream_idx}:{plen} ")),
        BenchPrefixMode::Warm => {
            (concurrency > 1).then(|| format!("Stream {stream_idx} context: "))
        }
    }
}

fn assemble_synthetic_prompt(
    prefix_tokens: Option<&[i32]>,
    seed_tokens: &[i32],
    plen: usize,
) -> Vec<i32> {
    let mut synthetic = Vec::with_capacity(plen);
    if let Some(prefix) = prefix_tokens {
        synthetic.extend_from_slice(&prefix[..plen.min(prefix.len())]);
    }
    if seed_tokens.is_empty() {
        return synthetic;
    }
    while synthetic.len() < plen {
        let take = (plen - synthetic.len()).min(seed_tokens.len());
        synthetic.extend_from_slice(&seed_tokens[..take]);
    }
    synthetic
}

fn format_bench_table_row(
    plen: usize,
    decode: &DecodeMetrics,
    prefill: &PrefillMetrics,
    mtp_row: Option<(f64, f64)>,
) -> String {
    match mtp_row {
        Some((ms_per_round, avg_accept_len)) => format!(
            "{:<10} {:<12.2} {:<14.1} {:<12.2} {:<14.1} {:<12.2} {:<14.2}",
            plen,
            decode.ttft_s * 1000.0,
            prefill.actual_prefill_tps,
            decode.tpot_ms,
            decode.decode_tps,
            ms_per_round,
            avg_accept_len,
        ),
        None => format!(
            "{:<10} {:<12.2} {:<14.1} {:<12.2} {:<14.1}",
            plen,
            decode.ttft_s * 1000.0,
            prefill.actual_prefill_tps,
            decode.tpot_ms,
            decode.decode_tps,
        ),
    }
}

fn format_prefill_detail_line(
    prefix_mode: BenchPrefixMode,
    prefill: &PrefillMetrics,
    engine_new: u64,
    engine_cached: u64,
    ttft_s: f64,
) -> String {
    format!(
        "  -> prefill mode={} logical={} new={} cached={} hit={:.1}% actual_prefill_tps={:.1} logical_input_tps={:.1} engine_new={} engine_cached={} ttft={:.2}ms",
        prefix_mode.as_str(),
        prefill.logical_tokens,
        prefill.new_prefill_tokens,
        prefill.cached_tokens,
        prefill.cache_hit_ratio * 100.0,
        prefill.actual_prefill_tps,
        prefill.logical_input_tps,
        engine_new,
        engine_cached,
        ttft_s * 1000.0,
    )
}

struct DecodeMetrics {
    ttft_min_s: f64,
    ttft_p50_s: f64,
    ttft_s: f64,
    wall_total_s: f64,
    stream_seconds: f64,
    tpot_ms: f64,
    decode_tps: f64,
}

fn median_sorted(sorted: &[f64]) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    if n.is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

fn decode_metrics(start: Instant, streams: &[StreamTiming]) -> Result<DecodeMetrics> {
    let first = streams
        .iter()
        .map(|s| s.first)
        .min()
        .context("no benchmark streams")?;
    let last = streams
        .iter()
        .map(|s| s.last)
        .max()
        .context("no benchmark streams")?;
    let elapsed = last.duration_since(first).as_secs_f64();
    let wall_total_s = last.duration_since(start).as_secs_f64();
    let decoded = streams.iter().map(|s| s.decoded).sum::<usize>() as f64;
    let stream_seconds: f64 = streams
        .iter()
        .map(|s| s.last.duration_since(s.first).as_secs_f64())
        .sum();
    let mut ttfts: Vec<f64> = streams
        .iter()
        .map(|s| s.first.duration_since(start).as_secs_f64())
        .collect();
    ttfts.sort_by(f64::total_cmp);
    let ttft_min_s = ttfts.first().copied().unwrap_or(0.0);
    let ttft_p50_s = median_sorted(&ttfts);
    let ttft_s = ttfts.last().copied().unwrap_or(0.0);
    ensure!(
        elapsed > 0.0 && decoded > 0.0 && ttft_s > 0.0,
        "empty benchmark interval"
    );
    Ok(DecodeMetrics {
        ttft_min_s,
        ttft_p50_s,
        ttft_s,
        wall_total_s,
        stream_seconds,
        tpot_ms: 1000.0 * stream_seconds / decoded,
        decode_tps: decoded / elapsed,
    })
}

pub(crate) async fn run_bench(cfg: EngineConfig, opts: BenchOptions<'_>) -> Result<()> {
    let BenchOptions {
        prefill_lens,
        decode_steps,
        concurrency,
        max_concurrency_explicit,
        prompt,
        bench_sampling,
        prefix_mode,
        spec_gpu_timing,
        spec_suffix,
        scheduler_policy,
    } = opts;
    let engine = Arc::new(OnecatEngine::start_with_scheduler_config(
        cfg,
        scheduler_policy,
    )?);
    let plan = engine.plan();
    let st = engine.startup();
    let spec_tag = format_bench_spec_tag(plan, st.mtp_steps);
    let spec_active =
        st.mtp_steps > 0 && plan.accel.spec.active && plan.accel.spec.policy.method().is_some();
    println!("\n=== Startup Breakdown ===");
    println!("  boot_s          : {:.3} s", st.boot_s);
    println!(
        "  pread_h2d_s     : {:.3} s ({:.2} GB/s aggregate, {:.2} GB read)",
        st.pread_h2d_s,
        st.aggregate_gb_per_s,
        st.total_file_bytes as f64 / 1e9
    );
    println!("  broadcast_s     : {:.3} s", st.broadcast_s);
    println!("  repack_s        : {:.3} s", st.repack_s);
    println!(
        "  graph_s         : {:.3} s (buckets={:?}, mtp_steps={}, mtp_buckets={:?})",
        st.graph_s, st.captured_buckets, st.mtp_steps, st.mtp_captured_buckets
    );
    println!("  total_ready_s   : {:.3} s", st.total_ready_s);
    let (kv_line1, kv_line2) = format_kv_startup_lines(&st.kv_resident);
    println!("{kv_line1}");
    println!("{kv_line2}");
    println!(
        "{}",
        format_bench_concurrency_line(concurrency, plan.max_concurrency, max_concurrency_explicit)
    );
    println!("{}", format_bench_spec_line(plan, st.mtp_steps));
    println!(
        "  lm_head         : {} ({})",
        plan.accel.lm_head.policy.as_str(),
        plan.accel.lm_head.reason
    );

    // 1. Greedy deterministic prompt check
    println!("\n=== Greedy Determinism Check ===");
    let prompt_tokens = engine.encode(prompt)?;
    let greedy = SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: -1,
        max_tokens: 48,
        stop_token_ids: Vec::new(),
        stop_strings: Vec::new(),
        seed: bench_sampling.seed,
        ..SamplingParams::default()
    };
    let stats_pre_det = engine.stats();
    let mut handle = engine.submit(prompt_tokens, greedy);
    let mut out_text = String::new();
    let mut out_ids = Vec::new();
    loop {
        let tok = handle
            .next_token()
            .await
            .context("greedy prompt stream ended without a finish reason")?;
        check_token("greedy_check", 0, &tok)?;
        out_ids.push(tok.token_id);
        out_text.push_str(&tok.text_delta);
        if tok.finish_reason.is_some() {
            break;
        }
    }
    let stats_post_det = wait_settled_stats(&engine).await;
    println!("Prompt : {prompt:?}");
    println!("Output : {out_text:?}");
    println!("Tokens : {:?}", &out_ids[..out_ids.len().min(16)]);
    if spec_active {
        let rounds = stats_post_det
            .mtp_rounds
            .saturating_sub(stats_pre_det.mtp_rounds);
        let accepted = stats_post_det
            .mtp_accepted_tokens
            .saturating_sub(stats_pre_det.mtp_accepted_tokens);
        let avg_acc = if rounds > 0 {
            accepted as f64 / rounds as f64
        } else {
            0.0
        };
        println!(
            "MTP    : spec={spec_tag} mtp_steps={} rounds={} accepted={} avg_accept_len={:.2}",
            st.mtp_steps, rounds, accepted, avg_acc
        );
    }

    // 2. Prefill & Decode throughput sweep
    let mode_label = if bench_sampling.is_pure_greedy() {
        format!("greedy,seed={}", bench_sampling.seed)
    } else {
        format!(
            "temp={:.2},top_p={:.2},top_k={},min_p={:.2},rep={:.2},seed={}",
            bench_sampling.temperature,
            bench_sampling.top_p,
            bench_sampling.top_k,
            bench_sampling.min_p,
            bench_sampling.repetition_penalty,
            bench_sampling.seed,
        )
    };
    println!(
        "\n=== Throughput Benchmark (workload_concurrency={concurrency}, resource_max_concurrency={}, decode_steps={decode_steps}, spec={spec_tag}, mtp_steps={}, prefix_mode={}, {mode_label}) ===",
        plan.max_concurrency,
        st.mtp_steps,
        prefix_mode.as_str(),
    );
    if st.mtp_steps > 0 {
        println!(
            "{:<10} {:<12} {:<14} {:<12} {:<14} {:<12} {:<14}",
            "Prefill",
            "TTFT (ms)",
            "Prefill tok/s",
            "TPOT (ms)",
            "Decode tok/s",
            "ms/round",
            "avg_accept_len"
        );
    } else {
        println!(
            "{:<10} {:<12} {:<14} {:<12} {:<14}",
            "Prefill", "TTFT (ms)", "Prefill tok/s", "TPOT (ms)", "Decode tok/s"
        );
    }

    let seed_tokens = engine.encode("The quick brown fox jumps over the lazy dog. ")?;
    ensure!(
        !seed_tokens.is_empty(),
        "tokenizer returned an empty benchmark prompt"
    );
    println!(
        "Timing scope: TTFT = submit_batch to last 1st token. Prefill tok/s = new uncached tokens / TTFT (logical_input_tps = logical tokens / TTFT). Decode tok/s = post-first tokens / (last token - earliest 1st token). TPOT and ms/round use summed per-stream decode times."
    );
    // Warm up lazy CUDA Graph buckets (e.g. C=8/16/32/64) before timing so one-time capture
    // latency does not pollute short steady-state decode measurements. Warmup is isolated from
    // formal timing: natural early EOS on a warmup prompt retries with a bounded longer neutral
    // prompt instead of aborting the benchmark, while real stream errors still fail loudly.
    if concurrency > 4 {
        for attempt in 0..WARMUP_MAX_ATTEMPTS {
            let warm_len = warmup_prompt_len(attempt);
            let mut warmup_inputs = Vec::with_capacity(concurrency);
            for r in 0..concurrency {
                let warm_pfx = engine.encode(&format!("@warmup:{attempt}:{r} "))?;
                let warm_toks = assemble_synthetic_prompt(Some(&warm_pfx), &seed_tokens, warm_len);
                let mut params = bench_sampling.clone();
                params.max_tokens = WARMUP_DECODE_STEPS;
                params.seed = derive_stream_seed(bench_sampling.seed, r);
                warmup_inputs.push((warm_toks, params));
            }
            let warmup_handles = engine.submit_batch(warmup_inputs);
            let mut warmup_tasks = tokio::task::JoinSet::new();
            for (stream_idx, stream) in warmup_handles.into_iter().enumerate() {
                warmup_tasks.spawn(run_warmup_stream(stream_idx, stream));
            }
            let mut outcomes = Vec::with_capacity(concurrency);
            while let Some(res) = warmup_tasks.join_next().await {
                outcomes.push(res??);
            }
            let _ = wait_settled_stats(&engine).await;
            println!(
                "{}",
                format_warmup_summary(attempt + 1, WARMUP_MAX_ATTEMPTS, &outcomes)
            );
            if outcomes.iter().all(|o| o.generated >= 2) {
                break;
            }
        }
    }
    if spec_gpu_timing && st.mtp_steps > 0 {
        engine.set_spec_gpu_timing(true);
    }
    if spec_suffix {
        engine.set_suffix_drafts(true)?;
    }
    for (tier_idx, &plen) in prefill_lens.iter().enumerate() {
        let mut inputs = Vec::with_capacity(concurrency);
        for r in 0..concurrency {
            let header = build_prefix_header(prefix_mode, tier_idx, plen, r, concurrency);
            let prefix_tokens = match header.as_deref() {
                Some(text) => {
                    let toks = engine.encode(text)?;
                    ensure!(
                        !toks.is_empty(),
                        "tokenizer returned an empty prefix header"
                    );
                    Some(toks)
                }
                None => None,
            };
            let pfx = prefix_tokens.as_deref();
            let synthetic = assemble_synthetic_prompt(pfx, &seed_tokens, plen);
            let mut params = bench_sampling.clone();
            params.max_tokens = decode_steps;
            params.seed = derive_stream_seed(bench_sampling.seed, r);
            inputs.push((synthetic, params));
        }
        let mut timings = Vec::with_capacity(concurrency);
        let mut tasks = tokio::task::JoinSet::new();
        let _ = engine.drain_spec_round_samples();
        if spec_gpu_timing && st.mtp_steps > 0 {
            let _ = engine.drain_spec_gpu_timing_samples();
        }
        let stats_before = engine.stats();
        let start = Instant::now();
        // Enqueue all concurrent requests atomically under one lock & wakeup before spawning async
        // readers so the scheduler observes the full burst together.
        let handles = engine.submit_batch(inputs);
        if concurrency == 1 {
            for (stream_idx, stream) in handles.into_iter().enumerate() {
                timings.push(time_stream_indexed(plen, stream_idx, decode_steps, stream).await?);
            }
        } else {
            for (stream_idx, stream) in handles.into_iter().enumerate() {
                tasks.spawn(time_stream_indexed(plen, stream_idx, decode_steps, stream));
            }
        }
        while let Some(result) = tasks.join_next().await {
            timings.push(result??);
        }
        let early_stop_warning = format_early_stop_warning(plen, decode_steps, &timings);
        let decode = decode_metrics(start, &timings)?;
        let prefill = compute_prefill_metrics(&timings, decode.ttft_s)?;

        let stats_after = wait_settled_stats(&engine).await;
        let tier_spec = stats_after.spec.delta(&stats_before.spec);
        let tier_round_samples = if st.mtp_steps > 0 {
            engine.drain_spec_round_samples()
        } else {
            Vec::new()
        };
        let tier_gpu_samples = if spec_gpu_timing && st.mtp_steps > 0 {
            engine.drain_spec_gpu_timing_samples()
        } else {
            Vec::new()
        };
        let engine_new = stats_after
            .total_prompt_tokens
            .saturating_sub(stats_before.total_prompt_tokens);
        let engine_cached = stats_after
            .prefix_cache_hit_tokens
            .saturating_sub(stats_before.prefix_cache_hit_tokens);
        let mtp_row = if st.mtp_steps > 0 {
            let rounds = stats_after
                .mtp_rounds
                .saturating_sub(stats_before.mtp_rounds);
            let accepted = stats_after
                .mtp_accepted_tokens
                .saturating_sub(stats_before.mtp_accepted_tokens);
            let ms_per_round = if rounds > 0 {
                decode.stream_seconds * 1000.0 / rounds as f64
            } else {
                0.0
            };
            let avg_accept_len = if rounds > 0 {
                accepted as f64 / rounds as f64
            } else {
                0.0
            };
            Some((ms_per_round, avg_accept_len))
        } else {
            None
        };
        let row = format_bench_table_row(plen, &decode, &prefill, mtp_row);
        let detail = format_prefill_detail_line(
            prefix_mode,
            &prefill,
            engine_new,
            engine_cached,
            decode.ttft_s,
        );
        println!("{row}");
        println!("{detail}");
        let has_early_stop = early_stop_warning.is_some();
        if let Some(warning) = early_stop_warning {
            println!("{warning}");
        }
        if st.mtp_steps > 0 || tier_spec.spec_seq_rounds > 0 {
            let e2e_ms = mtp_row.and_then(|(ms, _)| (tier_spec.spec_seq_rounds > 0).then_some(ms));
            println!("{}", format_spec_detail_line(&tier_spec, e2e_ms));
        }
        println!("{}", format_decode_breakdown_line(&tier_spec));
        let full_spec_rounds = tier_spec.full_width_spec_rounds(concurrency);
        let full_reg_rounds = tier_spec.full_width_reg_rounds(concurrency);
        let expected_k = (!plan.spec_dynamic).then_some(st.mtp_steps);
        if st.mtp_steps > 0 && (tier_spec.spec_batch_rounds > 0 || !tier_round_samples.is_empty()) {
            let steady_wall = SpecSteadySummary::from_clean_full_width(
                &tier_round_samples,
                concurrency,
                expected_k,
            );
            let sample_count = tier_round_samples.len() as u64;
            let total_spec_rounds = tier_spec.spec_batch_rounds.max(sample_count);
            let steady_meta = crate::bench_report::SteadyTimingMeta {
                target_width: concurrency,
                expected_k,
                total_spec_rounds,
                missing_samples: total_spec_rounds.saturating_sub(sample_count),
                regular_decode_steps: tier_spec.regular_decode_steps,
                early_stop: has_early_stop,
            };
            println!(
                "{}",
                format_spec_steady_line(
                    &steady_wall,
                    steady_meta,
                    full_spec_rounds,
                    full_reg_rounds
                )
            );
        }
        if spec_gpu_timing && st.mtp_steps > 0 {
            let gpu_summary = SpecGpuTimingSummary::from_samples(&tier_gpu_samples);
            println!("{}", format_spec_gpu_timing_line(&gpu_summary, &tier_spec));
            let steady = SpecGpuTimingSummary::from_clean_full_width_samples(
                &tier_gpu_samples,
                concurrency,
                expected_k,
            );
            let sample_count = tier_gpu_samples.len() as u64;
            let total_spec_rounds = tier_spec.spec_batch_rounds.max(sample_count);
            let steady_meta = crate::bench_report::SteadyTimingMeta {
                target_width: concurrency,
                expected_k,
                total_spec_rounds,
                missing_samples: total_spec_rounds.saturating_sub(sample_count),
                regular_decode_steps: tier_spec.regular_decode_steps,
                early_stop: has_early_stop,
            };
            println!("{}", format_spec_gpu_steady_line(&steady, steady_meta));
        }
        if concurrency > 1 {
            let intervals: Vec<(Instant, Instant)> =
                timings.iter().map(|t| (t.first, t.last)).collect();
            let overlap = compute_stream_overlap(&intervals);
            let primary_full_rounds = if st.mtp_steps > 0 {
                full_spec_rounds
            } else {
                full_reg_rounds
            };
            println!(
                "{}",
                format_stream_concurrency_line(
                    concurrency,
                    decode.ttft_min_s * 1000.0,
                    decode.ttft_p50_s * 1000.0,
                    decode.ttft_s * 1000.0,
                    decode.wall_total_s * 1000.0,
                    overlap,
                    primary_full_rounds,
                    full_reg_rounds,
                )
            );
        }
    }
    if spec_gpu_timing {
        engine.set_spec_gpu_timing(false);
    }

    let final_stats = engine.stats();
    if final_stats.mtp_steps > 0 {
        println!("{}", format_mtp_summary_line(&final_stats));
    }

    Ok(())
}

async fn wait_settled_stats(engine: &OnecatEngine) -> onecat_engine::EngineStats {
    let deadline = Instant::now() + std::time::Duration::from_millis(50);
    loop {
        let st = engine.stats();
        if st.running_reqs == 0 || Instant::now() >= deadline {
            return st;
        }
        tokio::task::yield_now().await;
    }
}

#[cfg(test)]
#[path = "bench_tests.rs"]
mod bench_tests;
