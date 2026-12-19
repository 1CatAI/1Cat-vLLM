// SPDX-License-Identifier: Apache-2.0
// Unit tests for Prometheus metrics exposition & HTTP serving telemetry.

use std::sync::Arc;
use std::time::Duration;

use onecat_engine::EngineStats;

use super::*;

#[test]
fn test_metrics_counters_and_prometheus_output() {
    let metrics = Arc::new(ServeMetrics::new());
    {
        let g1 = metrics.start_request(EndpointKind::ChatCompletions);
        let g2 = metrics.start_request(EndpointKind::AnthropicMessages);
        assert_eq!(metrics.active_requests(), 2);
        metrics.observe_ttft(Duration::from_millis(50));
        metrics.observe_tpot(Duration::from_millis(10));
        metrics.record_tokens(120, 40);
        let prefix: Vec<i32> = (0..24).collect();
        metrics.observe_prompt_prefix(&prefix);
        metrics.observe_prompt_prefix(&prefix);
        metrics.sync_hicache_metrics(12, 34, 8_388_608);
        g1.finish_ok();
        g2.finish_err();
    }
    assert_eq!(metrics.active_requests(), 0);
    assert_eq!(metrics.requests_total(), 2);
    assert!((metrics.prefix_cache_hit_rate() - 0.5).abs() < 1e-6);

    let stats = EngineStats {
        ready_secs: 3.25,
        running_reqs: 1,
        kv_blocks_free: 900,
        kv_blocks_total: 1000,
        kv_util: 0.1,
        total_prompt_tokens: 120,
        total_completion_tokens: 40,
        last_prefill_tps: 8500.0,
        last_decode_tps: 145.5,
        mtp_steps: 4,
        mtp_rounds: 20,
        mtp_accepted_tokens: 58,
        avg_accept_len: 2.9,
        prefix_cache_hit_tokens: 96,
        prefix_cache_total_prompt_tokens: 120,
        prefix_cache_hits: 1,
        prefix_cache_lookups: 2,
        hicache_l2_blocks: 64,
        hicache_hits: 15,
        hicache_misses: 5,
        hicache_evictions: 40,
        hicache_prefetches: 22,
        gpu_step_in_flight: true,
        gpu_step_tokens: 4096,
        spec: onecat_engine::SpecTelemetryStats {
            spec_batch_rounds: 20,
            draft_proposed: 100,
            draft_accepted: 80,
            verified_tokens: 120,
            delivered_tokens: 62,
            trimmed_tokens: 18,
            spec_round_wall_us: 400_000,
            rounds_by_k: [0, 2, 4, 6, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 9],
            regular_decode_steps: 50,
            regular_decode_tokens: 50,
            regular_decode_wall_us: 750_000,
            ..onecat_engine::SpecTelemetryStats::default()
        },
        ..EngineStats::default()
    };
    let body = render_prometheus_with_serve(&stats, Some(&metrics), "qwen4-moe");
    assert!(body.contains("onecat_gpu_step_in_flight{model=\"qwen4-moe\"} 1"));
    assert!(body.contains("onecat_gpu_step_tokens{model=\"qwen4-moe\"} 4096"));
    assert!(body.contains("onecat_spec_decode_avg_accept_length{model=\"qwen4-moe\"} 2.9000"));
    // RSI-0049 speculative-decode telemetry: token flow, ratios, wall time, width distribution
    // and the regular-decode baseline.
    assert!(body.contains("onecat_spec_decode_draft_tokens_total{model=\"qwen4-moe\"} 100"));
    assert!(body.contains("onecat_spec_decode_draft_accepted_total{model=\"qwen4-moe\"} 80"));
    assert!(body.contains("onecat_spec_decode_verified_tokens_total{model=\"qwen4-moe\"} 120"));
    assert!(body.contains("onecat_spec_decode_delivered_tokens_total{model=\"qwen4-moe\"} 62"));
    assert!(body.contains("onecat_spec_decode_trimmed_tokens_total{model=\"qwen4-moe\"} 18"));
    assert!(body.contains("onecat_spec_decode_accept_ratio{model=\"qwen4-moe\"} 0.800000"));
    assert!(body.contains("onecat_spec_decode_avg_round_seconds{model=\"qwen4-moe\"} 0.020000"));
    assert!(body.contains("onecat_spec_decode_rounds_by_k{model=\"qwen4-moe\",width=\"2\"} 2"));
    assert!(body.contains("onecat_spec_decode_rounds_by_k{model=\"qwen4-moe\",width=\"4\"} 6"));
    assert!(body.contains("onecat_spec_decode_rounds_by_k{model=\"qwen4-moe\",width=\"8\"} 0"));
    // Wide suffix rounds (k above the drafter's own width) are exported too.
    assert!(body.contains(
        "onecat_spec_decode_rounds_by_k{model=\"qwen4-moe\",width=\"15\"} 9\n# HELP onecat_regular_decode_steps_total"
    ));
    assert!(body.contains("onecat_regular_decode_steps_total{model=\"qwen4-moe\"} 50"));
    assert!(body.contains("onecat_regular_decode_tokens_total{model=\"qwen4-moe\"} 50"));
    assert!(body.contains("onecat_regular_decode_avg_step_seconds{model=\"qwen4-moe\"} 0.015000"));
    // Every family must start on its own line: the HiCache block, the spec block and the
    // HTTP block each end with a newline so no `# HELP` is glued to a sample value.
    assert!(body.contains(
        "onecat_hicache_l2_bytes{model=\"qwen4-moe\"} 8388608\n# HELP onecat_spec_decode_draft_tokens_total"
    ));
    assert!(body.contains(
        "onecat_regular_decode_avg_step_seconds{model=\"qwen4-moe\"} 0.015000\n# HELP onecat_http_requests_active"
    ));
    assert!(body.contains("onecat_prefix_cache_hit_ratio{model=\"qwen4-moe\"} 0.800000"));
    assert!(body.contains("onecat_prefix_cache_cached_tokens_total{model=\"qwen4-moe\"} 96"));
    assert!(body.contains("onecat_prefix_cache_hit_rate{model=\"qwen4-moe\"} 0.500000"));
    assert!(body.contains("onecat_time_to_first_token_seconds_count{model=\"qwen4-moe\"} 1"));
    assert!(body.contains(
        "onecat_http_requests_total{model=\"qwen4-moe\",endpoint=\"anthropic_messages\"} 1"
    ));
    assert!(body.contains("onecat_http_rejected_429_total{model=\"qwen4-moe\"} 0"));
    assert!(body.contains("onecat_http_auth_failed_total{model=\"qwen4-moe\"} 0"));
    assert!(body.contains("onecat_http_inflight_requests{model=\"qwen4-moe\"} 0"));
    assert!(body.contains("onecat_hicache_l2_blocks{model=\"qwen4-moe\"} 64"));
    assert!(body.contains("onecat_hicache_l2_hits_total{model=\"qwen4-moe\"} 15"));
    assert!(body.contains("onecat_hicache_l2_misses_total{model=\"qwen4-moe\"} 5"));
    assert!(body.contains("onecat_hicache_l2_evicts_total{model=\"qwen4-moe\"} 40"));
    assert!(body.contains("onecat_hicache_l2_prefetches_total{model=\"qwen4-moe\"} 22"));
    assert!(body.contains("onecat_hicache_l2_bytes{model=\"qwen4-moe\"} 8388608"));
    assert!(body.contains("vllm:num_requests_running{model_name=\"qwen4-moe\"} 1"));
    assert!(body.contains("vllm:kv_cache_usage_perc{model_name=\"qwen4-moe\"} 0.100000"));
    assert!(body.contains("vllm:prefix_cache_hits_total{model_name=\"qwen4-moe\"} 96"));
    assert!(body.contains("vllm:prefix_cache_queries_total{model_name=\"qwen4-moe\"} 120"));
    assert!(body.contains("onecat_scheduler_prefill_yields_total{model=\"qwen4-moe\"} 0"));
    assert!(body.contains("onecat_scheduler_preemptions_total{model=\"qwen4-moe\"} 0"));
    assert!(body.contains("onecat_scheduler_itl_ms{model=\"qwen4-moe\",quantile=\"0.99\"} 0.000"));
    assert!(
        body.contains(
            "onecat_scheduler_queue_wait_ms{model=\"qwen4-moe\",quantile=\"0.95\"} 0.000"
        )
    );
}

#[test]
fn test_active_request_guard_records_outcome_exactly_once() {
    let metrics = Arc::new(ServeMetrics::new());
    {
        let mut g_err = metrics.start_request(EndpointKind::ChatCompletions);
        g_err.mark_err();
        g_err.mark_err(); // idempotent
        g_err.mark_ok(); // ignored after err
    }
    assert_eq!(metrics.requests_ok(), 0);
    assert_eq!(metrics.requests_err(), 1);
    assert_eq!(metrics.active_requests(), 0);

    {
        let mut g_ok = metrics.start_request(EndpointKind::Completions);
        g_ok.mark_ok();
        g_ok.mark_err(); // ignored after ok
    }
    assert_eq!(metrics.requests_ok(), 1);
    assert_eq!(metrics.requests_err(), 1);

    {
        let _g_aborted = metrics.start_request(EndpointKind::Responses);
    }
    assert_eq!(metrics.requests_ok(), 1);
    assert_eq!(metrics.requests_err(), 2);
    assert_eq!(metrics.active_requests(), 0);
}
