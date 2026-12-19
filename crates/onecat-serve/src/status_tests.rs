// SPDX-License-Identifier: Apache-2.0
// Unit tests for RSI-0037: /v1/1cat/status & /metrics engine-decode vs HTTP-output accounting.

use std::sync::Arc;

use onecat_engine::{
    EngineStats, PleWarmupSnapshot, ResidentKvSummary, SpecTelemetryStats, StartupBreakdown,
};
use serde_json::json;

use crate::metrics::{
    EndpointKind, MoeAccelMetricInfo, ServeMetrics, SpecDecodeMetricInfo,
    render_prometheus_with_accel, render_prometheus_with_serve, render_prometheus_with_spec,
};

use super::{
    build_kv_status, build_moe_accel_path, build_speculative_accel_path, build_speculative_status,
    build_startup_status, build_throughput_status,
};

#[test]
fn single_token_max_tokens_1_distinguishes_http_output_from_engine_decode() {
    let metrics = Arc::new(ServeMetrics::new());
    let g = metrics.start_request(EndpointKind::ChatCompletions);
    metrics.record_tokens(44, 1);
    g.finish_ok();

    let stats = EngineStats {
        total_prompt_tokens: 44,
        total_completion_tokens: 0,
        last_prefill_tps: 2294.26,
        last_decode_tps: 0.0,
        ..EngineStats::default()
    };

    let tp = build_throughput_status(&stats, &metrics);
    assert_eq!(tp["total_prompt_tokens"], 44);
    assert_eq!(tp["total_prefill_tokens"], 44);
    assert_eq!(tp["total_completion_tokens"], 0);
    assert_eq!(tp["total_decode_tokens"], 0);
    assert_eq!(tp["http_prompt_tokens"], 44);
    assert_eq!(tp["http_completion_tokens"], 1);
    assert_eq!(tp["last_decode_tps"], 0.0);
    assert_eq!(
        tp["total_completion_tokens_scope"],
        "engine_decode_steps_excluding_prefill_first_token"
    );
    assert_eq!(
        tp["http_completion_tokens_scope"],
        "http_served_output_tokens_including_prefill_first_token"
    );
    assert_eq!(
        tp["accounting"]["engine_decode_tokens"]["includes_prefill_first_token"],
        false
    );
    assert_eq!(
        tp["accounting"]["http_completion_tokens"]["includes_prefill_first_token"],
        true
    );
    assert_eq!(
        tp["accounting"]["engine_decode_tokens"]["prometheus_metric"],
        "onecat_generation_tokens_total"
    );
    assert_eq!(
        tp["accounting"]["http_completion_tokens"]["prometheus_metric"],
        "onecat_http_served_completion_tokens_total"
    );
}

#[test]
fn max_tokens_9_and_n2_reconcile_exact_first_token_per_choice_delta() {
    let metrics = Arc::new(ServeMetrics::new());
    let mut engine_decode_tokens = 0u64;
    let mut total_choices = 0u64;

    // 1) Chat n=1, max_tokens=9 -> 1 first token at prefill + 8 decode tokens.
    let g1 = metrics.start_request(EndpointKind::ChatCompletions);
    metrics.record_tokens(32, 9);
    g1.finish_ok();
    engine_decode_tokens += 8;
    total_choices += 1;

    // 2) Chat n=2, max_tokens=9 -> 2 first tokens at prefill + 16 decode tokens.
    let g2 = metrics.start_request(EndpointKind::ChatCompletions);
    metrics.record_tokens(32, 18);
    g2.finish_ok();
    engine_decode_tokens += 16;
    total_choices += 2;

    // 3) Chat n=2, max_tokens=1 -> 2 first tokens at prefill + 0 decode tokens.
    let g3 = metrics.start_request(EndpointKind::ChatCompletions);
    metrics.record_tokens(32, 2);
    g3.finish_ok();
    total_choices += 2;

    let stats = EngineStats {
        total_prompt_tokens: 48,
        total_completion_tokens: engine_decode_tokens,
        last_prefill_tps: 5120.0,
        last_decode_tps: 142.5,
        ..EngineStats::default()
    };

    let tp = build_throughput_status(&stats, &metrics);
    assert_eq!(tp["total_completion_tokens"], 24);
    assert_eq!(tp["total_decode_tokens"], 24);
    assert_eq!(tp["http_completion_tokens"], 29);
    assert_eq!(tp["last_decode_tps"], 142.5);
    let http_out = tp["http_completion_tokens"].as_u64().unwrap();
    let eng_dec = tp["total_decode_tokens"].as_u64().unwrap();
    assert_eq!(http_out - eng_dec, total_choices);
    assert_eq!(tp["http_prompt_tokens"], 96);
    assert_eq!(tp["total_prompt_tokens"], 48);
}

#[test]
fn full_rsi0037_matrix_reconciles_status_and_prometheus_counters() {
    let metrics = Arc::new(ServeMetrics::new());
    let mut engine_decode_tokens = 0u64;
    let mut engine_prefill_tokens = 0u64;
    let mut total_choices = 0u64;

    // Reproduces the 24-request per-server QA matrix from RSI-0037:
    // stream in {false, true} x cap in {1, 9} x {chat(1), multi(2), msg(1), resp(1), plain(1), batch(4)}.
    let endpoints = [
        (EndpointKind::ChatCompletions, 1usize, 44usize, 44usize),
        (EndpointKind::ChatCompletions, 2usize, 44usize, 12usize),
        (EndpointKind::AnthropicMessages, 1usize, 44usize, 12usize),
        (EndpointKind::Responses, 1usize, 44usize, 12usize),
        (EndpointKind::Completions, 1usize, 24usize, 24usize),
        (EndpointKind::Completions, 4usize, 52usize, 20usize),
    ];

    for _stream in [false, true] {
        for cap in [1usize, 9usize] {
            for (kind, choices, logical_prompt, uncached_prefill) in endpoints {
                let g = metrics.start_request(kind);
                metrics.record_tokens(logical_prompt, choices * cap);
                g.finish_ok();
                engine_prefill_tokens += uncached_prefill as u64;
                engine_decode_tokens += (choices * (cap - 1)) as u64;
                total_choices += choices as u64;
            }
        }
    }

    assert_eq!(total_choices, 40);
    assert_eq!(metrics.served_completion_tokens(), 200);
    assert_eq!(engine_decode_tokens, 160);

    let stats = EngineStats {
        total_prompt_tokens: engine_prefill_tokens,
        total_completion_tokens: engine_decode_tokens,
        last_prefill_tps: 4200.0,
        last_decode_tps: 168.0,
        ..EngineStats::default()
    };

    let tp = build_throughput_status(&stats, &metrics);
    assert_eq!(tp["total_completion_tokens"], 160);
    assert_eq!(tp["total_decode_tokens"], 160);
    assert_eq!(tp["http_completion_tokens"], 200);
    let http_out = tp["http_completion_tokens"].as_u64().unwrap();
    let eng_dec = tp["total_completion_tokens"].as_u64().unwrap();
    assert_eq!(http_out - eng_dec, total_choices);
    assert_eq!(tp["total_prompt_tokens"], engine_prefill_tokens);
    assert_eq!(tp["http_prompt_tokens"], metrics.served_prompt_tokens());

    let prom = render_prometheus_with_serve(&stats, Some(&metrics), "qwen2.5-7b");
    let eng_prompt_line =
        format!("onecat_prompt_tokens_total{{model=\"qwen2.5-7b\"}} {engine_prefill_tokens}");
    let http_prompt_line = format!(
        "onecat_http_served_prompt_tokens_total{{model=\"qwen2.5-7b\"}} {}",
        metrics.served_prompt_tokens()
    );
    assert!(prom.contains("onecat_generation_tokens_total{model=\"qwen2.5-7b\"} 160"));
    assert!(prom.contains("onecat_http_served_completion_tokens_total{model=\"qwen2.5-7b\"} 200"));
    assert!(prom.contains(&eng_prompt_line));
    assert!(prom.contains(&http_prompt_line));
    assert!(prom.contains("excludes the prefill-emitted first token per choice"));
    assert!(prom.contains("includes the prefill-emitted first token per choice"));
    assert!(prom.contains("excludes prefix-cache hits"));
    assert!(prom.contains("includes prefix-cache hits"));
}

#[test]
fn cancel_and_timeout_reconciliation_reflects_divergent_engine_vs_http_accounting() {
    // Case A: SSE / Anthropic / Responses timeout after 1 prefill + 3 decode tokens emitted.
    let sse_metrics = Arc::new(ServeMetrics::new());
    let g_sse = sse_metrics.start_request(EndpointKind::AnthropicMessages);
    sse_metrics.record_tokens(64, 4);
    g_sse.finish_err();
    let sse_stats = EngineStats {
        total_prompt_tokens: 64,
        total_completion_tokens: 3,
        ..EngineStats::default()
    };
    let tp_sse = build_throughput_status(&sse_stats, &sse_metrics);
    assert_eq!(tp_sse["total_decode_tokens"], 3);
    assert_eq!(tp_sse["http_completion_tokens"], 4);

    // Case B: Non-streaming OpenAI 504 timeout discards partial output (HTTP records 0 while engine
    // already committed 5 decode steps before cancellation).
    let timeout_metrics = Arc::new(ServeMetrics::new());
    let g_timeout = timeout_metrics.start_request(EndpointKind::ChatCompletions);
    timeout_metrics.record_tokens(64, 0);
    g_timeout.finish_err();
    let timeout_stats = EngineStats {
        total_prompt_tokens: 64,
        total_completion_tokens: 5,
        ..EngineStats::default()
    };
    let tp_timeout = build_throughput_status(&timeout_stats, &timeout_metrics);
    assert_eq!(tp_timeout["total_completion_tokens"], 5);
    assert_eq!(tp_timeout["total_decode_tokens"], 5);
    assert_eq!(tp_timeout["http_completion_tokens"], 0);
    assert_eq!(tp_timeout["http_prompt_tokens"], 64);

    // Case C: Abrupt SSE client disconnect drops guard before record_tokens while engine committed
    // 2 decode steps prior to cancellation.
    let cancel_metrics = Arc::new(ServeMetrics::new());
    {
        let _g_drop = cancel_metrics.start_request(EndpointKind::Responses);
    }
    assert_eq!(cancel_metrics.requests_err(), 1);
    let cancel_stats = EngineStats {
        total_prompt_tokens: 64,
        total_completion_tokens: 2,
        ..EngineStats::default()
    };
    let tp_cancel = build_throughput_status(&cancel_stats, &cancel_metrics);
    assert_eq!(tp_cancel["total_decode_tokens"], 2);
    assert_eq!(tp_cancel["http_completion_tokens"], 0);
    assert_eq!(tp_cancel["http_prompt_tokens"], 0);
    let http_acct = &tp_cancel["accounting"]["http_completion_tokens"];
    let dec_acct = &tp_cancel["accounting"]["engine_decode_tokens"];
    let http_doc = http_acct["on_cancel_or_timeout"].as_str().unwrap();
    let dec_doc = dec_acct["on_cancel_or_timeout"].as_str().unwrap();
    assert!(http_doc.contains("abrupt SSE client disconnect"));
    assert!(dec_doc.contains("committed GPU decode steps"));
}

#[test]
fn startup_status_serializes_ple_warmup_pending_and_progress() {
    let startup = StartupBreakdown {
        total_ready_s: 14.25,
        pread_h2d_s: 7.5,
        graph_s: 5.1,
        captured_buckets: vec![1, 2, 4, 8],
        mtp_captured_buckets: vec![1, 2, 4],
        ..StartupBreakdown::default()
    };

    // Non-PLE model: backward-compatible startup fields with ple_warmup_pending = false.
    let non_ple = build_startup_status(&startup, None);
    assert_eq!(non_ple["total_ready_s"], 14.25);
    assert_eq!(non_ple["pread_h2d_s"], 7.5);
    assert_eq!(non_ple["graph_s"], 5.1);
    assert_eq!(non_ple["captured_buckets"], json!([1, 2, 4, 8]));
    assert_eq!(non_ple["mtp_captured_buckets"], json!([1, 2, 4]));
    assert_eq!(non_ple["ple_warmup_pending"], false);
    assert!(non_ple.get("ple_warmup_progress_pct").is_none());

    // Cold Qwen4 instance warming PLE table in background.
    let warming_snap = PleWarmupSnapshot {
        active: true,
        bytes_done: 5_000_000_000,
        bytes_total: 20_000_000_000,
        completed_once: false,
    };
    let warming = build_startup_status(&startup, Some(warming_snap));
    assert_eq!(warming["ple_warmup_pending"], true);
    assert_eq!(warming["ple_warmup_progress_pct"], 25.0);
    assert_eq!(warming["ple_warmup_bytes_done"], 5_000_000_000u64);
    assert_eq!(warming["ple_warmup_bytes_total"], 20_000_000_000u64);

    // Warm / completed Qwen4 instance ready for full-speed PLE lookups.
    let warm_snap = PleWarmupSnapshot {
        active: false,
        bytes_done: 20_000_000_000,
        bytes_total: 20_000_000_000,
        completed_once: true,
    };
    let warm = build_startup_status(&startup, Some(warm_snap));
    assert_eq!(warm["ple_warmup_pending"], false);
    assert_eq!(warm["ple_warmup_progress_pct"], 100.0);
    assert_eq!(warm["ple_warmup_bytes_done"], 20_000_000_000u64);
    assert_eq!(warm["ple_warmup_bytes_total"], 20_000_000_000u64);
}

#[test]
fn rsi_0048_and_0049_status_kv_and_speculative_json_contract() {
    let startup = StartupBreakdown {
        kv_resident: ResidentKvSummary {
            block_size: 16,
            planned_kv_blocks: 27_024,
            planned_kv_capacity_tokens: 432_368,
            usable_kv_blocks: 25_790,
            usable_kv_capacity_tokens: 412_640,
            limiting_rank: 1,
            graph_padding_blocks_excluded: 1,
            effective_max_context: 131_328,
            configured_max_concurrency: 16,
            kv_full_ctx_slots: 3,
            usable_gdn_slots: 16,
            prefix_gdn_slots: 48,
            per_rank_usable_kv_blocks: vec![25_800, 25_790, 25_805, 25_801],
        },
        ..StartupBreakdown::default()
    };

    let mut stats = EngineStats {
        kv_blocks_total: 25_790,
        kv_blocks_free: 20_000,
        kv_util: 0.2245,
        mtp_steps: 7,
        ..EngineStats::default()
    };

    // 1. RSI-0048: /v1/1cat/status kv payload reconciles resident vs pre-load estimate & ceilings.
    let kv = build_kv_status(&stats, &startup, 16, 131_328, 16);
    assert_eq!(kv["blocks_total"], 25_790);
    assert_eq!(kv["capacity_tokens"], 412_640);
    assert_eq!(kv["planned_blocks_est"], 27_024);
    assert_eq!(kv["planned_capacity_tokens_est"], 432_368);
    assert_eq!(kv["limiting_rank"], 1);
    assert_eq!(kv["graph_padding_blocks_excluded"], 1);
    assert_eq!(kv["effective_max_context"], 131_328);
    assert_eq!(kv["configured_max_concurrency"], 16);
    assert_eq!(kv["kv_full_ctx_slots"], 3);
    assert_eq!(kv["usable_gdn_slots"], 16);
    assert_eq!(kv["prefix_gdn_slots"], 48);
    assert_eq!(kv["prefix_state_slots"], 48);
    assert_eq!(kv["warm_prefix_streams"], 16);
    assert_eq!(kv["warm_prefix_limited_by"], "configured_max_conc");

    // 1b. RSI-0073: when prefix_gdn_slots < configured_max_concurrency (e.g. 16 GiB C64),
    // status surfaces the exact warm-prefix ceiling and limiter instead of hiding the cliff.
    let mut gdn_capped_startup = startup.clone();
    gdn_capped_startup.kv_resident.configured_max_concurrency = 64;
    gdn_capped_startup.kv_resident.usable_gdn_slots = 64;
    gdn_capped_startup.kv_resident.prefix_gdn_slots = 25;
    let kv_capped = build_kv_status(&stats, &gdn_capped_startup, 16, 131_328, 64);
    assert_eq!(kv_capped["usable_gdn_slots"], 64);
    assert_eq!(kv_capped["prefix_gdn_slots"], 25);
    assert_eq!(kv_capped["warm_prefix_streams"], 25);
    assert_eq!(kv_capped["warm_prefix_limited_by"], "gdn_prefix_slots");

    // 2. RSI-0049: zero proposed drafts yields null draft_accept_rate (never NaN / >1.0).
    let idle_spec = build_speculative_status(Some("dflash2"), false, &stats).unwrap();
    assert_eq!(idle_spec["method"], "dflash2");
    assert_eq!(idle_spec["draft_proposed"], 0);
    assert!(idle_spec["draft_accept_rate"].is_null());
    assert!(idle_spec["draft_delivered_rate"].is_null());

    // 3. RSI-0049: populated speculative + regular decode telemetry.
    stats.mtp_rounds = 10;
    stats.mtp_accepted_tokens = 63;
    stats.avg_accept_len = 6.3;
    stats.spec = SpecTelemetryStats {
        spec_batch_rounds: 10,
        spec_seq_rounds: 10,
        draft_proposed: 70,
        draft_accepted: 56,
        draft_delivered: 53,
        verified_tokens: 66,
        delivered_tokens: 63,
        trimmed_tokens: 3,
        rounds_by_k: [0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0],
        regular_decode_steps: 2,
        regular_decode_tokens: 2,
        ..SpecTelemetryStats::default()
    };
    let active_spec = build_speculative_status(Some("dflash2"), false, &stats).unwrap();
    assert_eq!(active_spec["spec_batch_rounds"], 10);
    assert_eq!(active_spec["draft_proposed"], 70);
    assert_eq!(active_spec["draft_accepted"], 56);
    assert_eq!(active_spec["draft_delivered"], 53);
    assert_eq!(active_spec["verified_tokens"], 66);
    assert_eq!(active_spec["trimmed_tokens"], 3);
    assert!((active_spec["draft_accept_rate"].as_f64().unwrap() - 0.8).abs() < 1e-12);
    assert!((active_spec["draft_delivered_rate"].as_f64().unwrap() - (53.0 / 70.0)).abs() < 1e-12);
    assert_eq!(
        active_spec["rounds_by_k"],
        json!([0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0])
    );
    assert_eq!(active_spec["regular_decode_steps"], 2);
    assert_eq!(active_spec["regular_decode_tokens"], 2);

    // 4. Speculative disabled (mtp_steps == 0) returns None.
    stats.mtp_steps = 0;
    assert!(build_speculative_status(Some("dflash2"), false, &stats).is_none());
}

#[test]
fn rsi_0054_status_acceleration_and_metrics_match_active_spec_route() {
    // 1. Native MTP-4 fixed (no DFlash2): status, acceleration, and metrics agree on mtp/fixed.
    let mtp4_stats = EngineStats {
        mtp_steps: 4,
        ..EngineStats::default()
    };
    let mtp4_status = build_speculative_status(Some("mtp"), false, &mtp4_stats).unwrap();
    assert_eq!(mtp4_status["method"], "mtp");
    assert_eq!(mtp4_status["num_speculative_tokens"], 4);
    assert_eq!(mtp4_status["dynamic"], false);

    let (has_spec, mtp4_accel) = build_speculative_accel_path(
        true,
        Some("mtp"),
        "mtp_autoregressive",
        "native MTP-4 (fixed K=4) autoregressive draft + 40L target verify",
        false,
        4,
    );
    assert!(has_spec);
    assert_eq!(mtp4_accel["enabled"], true);
    assert_eq!(mtp4_accel["method"], "mtp");
    assert_eq!(mtp4_accel["policy"], "mtp_autoregressive");
    assert_eq!(mtp4_accel["steps"], 4);
    assert_eq!(mtp4_accel["dynamic"], false);

    let mtp4_prom = render_prometheus_with_spec(
        &mtp4_stats,
        None,
        Some(SpecDecodeMetricInfo {
            method: Some("mtp"),
            policy: "mtp_autoregressive",
            dynamic: false,
            active: true,
        }),
        "qwen4-nvfp4",
    );
    assert!(mtp4_prom.contains(
        "onecat_spec_decode_info{model=\"qwen4-nvfp4\",method=\"mtp\",policy=\"mtp_autoregressive\",dynamic=\"false\"} 1"
    ));

    // 2. DFlash2-7 dynamic: status, acceleration, and metrics agree on dflash2/dynamic.
    let df7_stats = EngineStats {
        mtp_steps: 7,
        ..EngineStats::default()
    };
    let df7_status = build_speculative_status(Some("dflash2"), true, &df7_stats).unwrap();
    assert_eq!(df7_status["method"], "dflash2");
    assert_eq!(df7_status["dynamic"], true);
    let (has_df, df7_accel) = build_speculative_accel_path(
        true,
        Some("dflash2"),
        "dflash2_parallel",
        "DFlash2-7 (dynamic K<=7) parallel block draft + zero-bubble split L0/L1-47 (48L) verify",
        true,
        7,
    );
    assert!(has_df);
    assert_eq!(df7_accel["method"], "dflash2");
    assert_eq!(df7_accel["policy"], "dflash2_parallel");
    assert_eq!(df7_accel["dynamic"], true);

    // 3. No drafter / inactive policy hides speculative even if stale steps were non-zero.
    let (has_none, none_accel) = build_speculative_accel_path(
        false,
        None,
        "none",
        "no DFlash2 or MTP drafter weights present in model/pack",
        true,
        4,
    );
    assert!(!has_none);
    assert_eq!(none_accel["enabled"], false);
    assert_eq!(none_accel["policy"], "none");
    assert_eq!(none_accel["steps"], 0);
    assert!(none_accel["method"].is_null());
    assert_eq!(none_accel["dynamic"], false);

    let off_stats = EngineStats {
        mtp_steps: 0,
        ..EngineStats::default()
    };
    let off_prom = render_prometheus_with_spec(
        &off_stats,
        None,
        Some(SpecDecodeMetricInfo {
            method: Some("mtp"),
            policy: "mtp_autoregressive",
            dynamic: true,
            active: true,
        }),
        "qwen4-nodraft",
    );
    assert!(off_prom.contains(
        "onecat_spec_decode_info{model=\"qwen4-nodraft\",method=\"none\",policy=\"none\",dynamic=\"false\"} 0"
    ));

    // 4. K=1 never reports dynamic=true.
    let k1_stats = EngineStats {
        mtp_steps: 1,
        ..EngineStats::default()
    };
    let k1_status = build_speculative_status(Some("mtp"), true, &k1_stats).unwrap();
    assert_eq!(k1_status["dynamic"], false);
    let (_, k1_accel) = build_speculative_accel_path(
        true,
        Some("mtp"),
        "mtp_autoregressive",
        "fixed K=1",
        true,
        1,
    );
    assert_eq!(k1_accel["dynamic"], false);
}

#[test]
fn rsi0075_moe_accel_path_and_metrics_agree_for_nvfp4_and_fallbacks() {
    let (has_moe, nvfp4_path) = build_moe_accel_path(
        true,
        "skinny_nvfp4_qpn2_hcx",
        "SM70 TP4 NVLink skinny NVFP4 QPN2/VEC4 decode MoE (512E top-10) + 1-hop HCX AR; grouped NVFP4 prefill",
        "sm70_moe_fused_nvfp4",
        "nvfp4_group16",
    );
    assert!(has_moe);
    assert_eq!(nvfp4_path["enabled"], true);
    assert_eq!(nvfp4_path["policy"], "skinny_nvfp4_qpn2_hcx");
    assert_eq!(nvfp4_path["kernel"], "sm70_moe_fused_nvfp4");
    assert_eq!(nvfp4_path["quantization"], "nvfp4_group16");
    assert!(
        !nvfp4_path["reason"]
            .as_str()
            .unwrap()
            .contains("FP16 MoE fallback")
    );

    let (has_fp16_moe, fp16_path) = build_moe_accel_path(
        false,
        "none",
        "standard FP16 MoE fallback for quant=fp16",
        "sm70_moe_fused_fp16",
        "fp16",
    );
    assert!(has_fp16_moe);
    assert_eq!(fp16_path["enabled"], false);
    assert_eq!(fp16_path["policy"], "none");

    let (has_dense, dense_path) = build_moe_accel_path(
        false,
        "none",
        "dense model (num_experts=0)",
        "none (dense)",
        "nvfp4_group16",
    );
    assert!(!has_dense);
    assert_eq!(dense_path["enabled"], false);

    let prom = render_prometheus_with_accel(
        &EngineStats::default(),
        None,
        None,
        Some(MoeAccelMetricInfo {
            quant: "nvfp4_group16",
            policy: "skinny_nvfp4_qpn2_hcx",
            kernel: "sm70_moe_fused_nvfp4",
            active: true,
        }),
        "flash-next",
    );
    assert!(prom.contains(
        "onecat_moe_accel_info{model=\"flash-next\",quant=\"nvfp4_group16\",policy=\"skinny_nvfp4_qpn2_hcx\",kernel=\"sm70_moe_fused_nvfp4\"} 1"
    ));
}

#[test]
fn scheduler_status_exposes_sglang_policy_phase_and_itl_quantiles() {
    let stats = EngineStats {
        scheduler: onecat_engine::SchedulerMetricsSnapshot {
            policy: "lpm",
            phase: "decode_yield",
            conservativeness: 1.5,
            prefill_time_us: 250_000,
            decode_time_us: 750_000,
            prefill_time_share_pct: 25.0,
            decode_time_share_pct: 75.0,
            prefill_yields: 7,
            preemptions_total: 1,
            queue_wait_p50_ms: 4.2,
            queue_wait_p95_ms: 19.5,
            itl_p50_ms: 28.0,
            itl_p95_ms: 110.0,
            itl_p99_ms: 240.0,
            itl_max_ms: 310.0,
            itl_samples: 64,
        },
        ..EngineStats::default()
    };
    let cfg = onecat_engine::SchedulerPolicyConfig {
        schedule_conservativeness: 1.5,
        ..onecat_engine::SchedulerPolicyConfig::default()
    };
    let sched = super::build_scheduler_status(&stats, &cfg);
    assert_eq!(sched["policy"], "lpm");
    assert_eq!(sched["phase"], "decode_yield");
    assert_eq!(sched["radix_eviction_policy"], "state_cost");
    assert_eq!(sched["hybrid_checkpoints_level"], "fork_endpoint");
    assert_eq!(sched["prefill_yields"], 7);
    assert_eq!(sched["preemptions_total"], 1);
    assert_eq!(sched["itl_samples"], 64);
    assert!((sched["itl_p99_ms"].as_f64().unwrap() - 240.0).abs() < 1e-6);
    assert!((sched["prefill_time_share_pct"].as_f64().unwrap() - 25.0).abs() < 1e-6);
}
