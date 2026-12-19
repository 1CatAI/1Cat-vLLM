// SPDX-License-Identifier: Apache-2.0
// Unit tests for RSI-0035: honest actual vs logical prefill metrics and cold/warm prefix modes.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use clap::Parser;
use onecat_engine::{
    CancellationToken, EngineStats, FinishReason, GenerationHandle, ResidentKvSummary,
    SpecGpuTimingSample, SpecGpuTimingSummary, SpecTelemetryStats, TokenOutput,
};
use onecat_ops::DeviceInfo;
use onecat_plan::{EngineConfig, KvCodecKind, ModelConfig, SM70ExecutionPlan};
use serde_json::json;
use tokio::sync::mpsc;

use crate::bench_report::{
    SteadyTimingMeta, format_bench_concurrency_line, format_bench_spec_line, format_bench_spec_tag,
    format_decode_breakdown_line, format_kv_startup_lines, format_mtp_summary_line,
    format_spec_detail_line, format_spec_gpu_steady_line, format_spec_gpu_timing_line,
};
use crate::cli_args::{
    BenchPrefixMode, Cli, Commands, resolve_bench_max_concurrency, resolve_bench_max_context,
};
use crate::verify_ci::{BenchGateThresholds, evaluate_bench_gates, parse_bench_output};

use super::{
    DecodeMetrics, StreamTiming, WarmupStreamOutcome, assemble_synthetic_prompt,
    build_prefix_header, compute_prefill_metrics, decode_metrics, derive_stream_seed,
    format_bench_table_row, format_early_stop_warning, format_prefill_detail_line,
    format_warmup_summary, median_sorted, run_warmup_stream, time_stream, time_stream_indexed,
    warmup_prompt_len,
};

fn mock_stream(
    start: Instant,
    ttft_ms: u64,
    prompt_tokens: usize,
    cached_tokens: usize,
) -> StreamTiming {
    StreamTiming {
        stream_idx: 0,
        first: start + Duration::from_millis(ttft_ms),
        last: start + Duration::from_millis(ttft_ms + 100),
        decoded: 95,
        prompt_tokens,
        cached_tokens,
        finish_reason: Some(FinishReason::Length),
    }
}

fn byte_encode(text: &str, with_bos: bool) -> Vec<i32> {
    let mut out = Vec::with_capacity(text.len() + usize::from(with_bos));
    if with_bos {
        out.push(1);
    }
    for b in text.bytes() {
        out.push(100 + i32::from(b));
    }
    out
}

#[test]
fn prefill_metrics_zero_cache_cold_matches_logical_rate() {
    let start = Instant::now();
    let streams = [
        mock_stream(start, 928, 2048, 0),
        mock_stream(start, 928, 2048, 0),
        mock_stream(start, 928, 2048, 0),
        mock_stream(start, 928, 2048, 0),
    ];
    let pm = compute_prefill_metrics(&streams, 0.928).unwrap();
    assert_eq!(pm.logical_tokens, 8192);
    assert_eq!(pm.cached_tokens, 0);
    assert_eq!(pm.new_prefill_tokens, 8192);
    assert_eq!(pm.cache_hit_ratio, 0.0);
    assert!((pm.actual_prefill_tps - 8192.0 / 0.928).abs() < 1e-6);
    assert!((pm.actual_prefill_tps - pm.logical_input_tps).abs() < 1e-9);
}

#[test]
fn prefill_metrics_partial_cache_128_to_4096_separates_actual_from_logical() {
    let start = Instant::now();
    let streams = [
        mock_stream(start, 1000, 4096, 128),
        mock_stream(start, 1000, 4096, 128),
        mock_stream(start, 1000, 4096, 128),
        mock_stream(start, 1000, 4096, 128),
    ];
    let pm = compute_prefill_metrics(&streams, 1.0).unwrap();
    assert_eq!(pm.logical_tokens, 16_384);
    assert_eq!(pm.cached_tokens, 512);
    assert_eq!(pm.new_prefill_tokens, 15_872);
    assert!((pm.cache_hit_ratio - (512.0 / 16_384.0)).abs() < 1e-9);
    assert!((pm.actual_prefill_tps - 15_872.0).abs() < 1e-9);
    assert!((pm.logical_input_tps - 16_384.0).abs() < 1e-9);
    assert!(pm.actual_prefill_tps < pm.logical_input_tps);
}

#[test]
fn prefill_metrics_high_cache_2048_to_2049_prevents_inflated_prefill_tps() {
    let start = Instant::now();
    // Exact RSI-0035 repro: C=4 at plen=2049 after plen=2048 hits 2048/stream (8192/8196 cached).
    let streams = [
        mock_stream(start, 12, 2049, 2048),
        mock_stream(start, 12, 2049, 2048),
        mock_stream(start, 12, 2049, 2048),
        mock_stream(start, 12, 2049, 2048),
    ];
    let pm = compute_prefill_metrics(&streams, 0.012).unwrap();
    assert_eq!(pm.logical_tokens, 8196);
    assert_eq!(pm.cached_tokens, 8192);
    assert_eq!(pm.new_prefill_tokens, 4);
    assert!((pm.cache_hit_ratio - (8192.0 / 8196.0)).abs() < 1e-9);
    assert!((pm.actual_prefill_tps - (4.0 / 0.012)).abs() < 1e-6);
    assert!((pm.logical_input_tps - (8196.0 / 0.012)).abs() < 1e-6);
    assert!(pm.logical_input_tps > 600_000.0);
    assert!(pm.actual_prefill_tps < 400.0);
}

#[test]
fn prefill_metrics_clamps_oversized_cache_and_rejects_invalid_intervals() {
    let start = Instant::now();
    let streams = [mock_stream(start, 10, 128, 256)];
    let pm = compute_prefill_metrics(&streams, 0.01).unwrap();
    assert_eq!(pm.logical_tokens, 128);
    assert_eq!(pm.cached_tokens, 128);
    assert_eq!(pm.new_prefill_tokens, 0);
    assert_eq!(pm.cache_hit_ratio, 1.0);
    assert_eq!(pm.actual_prefill_tps, 0.0);
    assert!((pm.logical_input_tps - 12_800.0).abs() < 1e-6);

    assert!(compute_prefill_metrics(&[], 0.1).is_err());
    assert!(compute_prefill_metrics(&streams, 0.0).is_err());
    assert!(compute_prefill_metrics(&streams, -0.5).is_err());
    assert!(compute_prefill_metrics(&streams, f64::NAN).is_err());
    assert!(compute_prefill_metrics(&streams, f64::INFINITY).is_err());
}

#[test]
fn cold_mode_isolates_block0_across_duplicate_ascending_and_descending_tiers() {
    let seed = byte_encode("The quick brown fox jumps over the lazy dog. ", false);
    let sweeps: [&[usize]; 4] = [
        &[128, 4096],
        &[2048, 2048, 2049, 128],
        &[2049, 2049, 2048, 128],
        &[4096, 128],
    ];
    for with_bos in [false, true] {
        for concurrency in [1usize, 4, 8] {
            for sweep in sweeps {
                let mut seen_block0 = HashSet::new();
                for (tier_idx, &plen) in sweep.iter().enumerate() {
                    for r in 0..concurrency {
                        let hdr = build_prefix_header(
                            BenchPrefixMode::Cold,
                            tier_idx,
                            plen,
                            r,
                            concurrency,
                        )
                        .unwrap();
                        let pfx = byte_encode(&hdr, with_bos);
                        let prompt = assemble_synthetic_prompt(Some(&pfx), &seed, plen);
                        assert_eq!(prompt.len(), plen);
                        assert!(
                            seen_block0.insert(prompt[..16].to_vec()),
                            "cold mode block-0 collision at tier={tier_idx} plen={plen} r={r} bos={with_bos}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn warm_mode_shares_per_stream_prefix_across_tiers_for_explicit_cache_hits() {
    let seed = byte_encode("The quick brown fox jumps over the lazy dog. ", false);
    // C=1 warm mode shares the identical prefix across all lengths.
    let warm_c1_hdr = build_prefix_header(BenchPrefixMode::Warm, 0, 2048, 0, 1);
    assert!(warm_c1_hdr.is_none());
    let p_2048 = assemble_synthetic_prompt(None, &seed, 2048);
    let p_2049 = assemble_synthetic_prompt(None, &seed, 2049);
    let p_128 = assemble_synthetic_prompt(None, &seed, 128);
    assert_eq!(&p_2049[..2048], &p_2048[..]);
    assert_eq!(&p_2048[..128], &p_128[..]);

    // C=4 warm mode keeps each stream's prefix identical across tiers while keeping streams distinct.
    let mut stream_block0s = HashSet::new();
    for r in 0..4usize {
        let h0 = build_prefix_header(BenchPrefixMode::Warm, 0, 2048, r, 4).unwrap();
        let h1 = build_prefix_header(BenchPrefixMode::Warm, 1, 2048, r, 4).unwrap();
        let h2 = build_prefix_header(BenchPrefixMode::Warm, 2, 2049, r, 4).unwrap();
        let h3 = build_prefix_header(BenchPrefixMode::Warm, 3, 128, r, 4).unwrap();
        assert_eq!(h0, h1);
        assert_eq!(h0, h2);
        assert_eq!(h0, h3);
        let pfx = byte_encode(&h0, false);
        let w2048 = assemble_synthetic_prompt(Some(&pfx), &seed, 2048);
        let w2049 = assemble_synthetic_prompt(Some(&pfx), &seed, 2049);
        assert_eq!(&w2049[..2048], &w2048[..]);
        assert!(stream_block0s.insert(w2048[..16].to_vec()));
    }
}

#[test]
fn formatted_bench_output_preserves_verify_ci_parser_contract() {
    let start = Instant::now();
    let decode = DecodeMetrics {
        ttft_min_s: 0.0881,
        ttft_p50_s: 0.0900,
        ttft_s: 0.0921,
        wall_total_s: 0.612,
        stream_seconds: 0.520,
        tpot_ms: 8.25,
        decode_tps: 121.2,
    };
    let cold_streams = [mock_stream(start, 92, 1024, 0)];
    let cold_pm = compute_prefill_metrics(&cold_streams, decode.ttft_s).unwrap();
    let mtp_stdout = format!(
        "  total_ready_s   : 5.420 s\nTokens : [791, 6864, 315, 9822, 374]\n{}\n{}\n",
        format_bench_table_row(1024, &decode, &cold_pm, Some((31.50, 3.82))),
        format_prefill_detail_line(BenchPrefixMode::Cold, &cold_pm, 1024, 0, decode.ttft_s),
    );
    let parsed_mtp = parse_bench_output(&mtp_stdout);
    assert_eq!(parsed_mtp.rows.len(), 1);
    assert_eq!(parsed_mtp.rows[0].prefill_len, 1024);
    assert!((parsed_mtp.rows[0].prefill_tps - 11118.3).abs() < 0.2);
    assert_eq!(parsed_mtp.rows[0].ms_per_round, Some(31.50));
    assert_eq!(parsed_mtp.rows[0].avg_accept_len, Some(3.82));
    let thr = BenchGateThresholds {
        expected_token_prefix: vec![791, 6864, 315],
        max_ready_s: 10.0,
        min_decode_tps: Some(122.0),
        max_ms_per_round: Some(31.0),
        max_regression_pct: 3.0,
    };
    assert!(evaluate_bench_gates("qwen", &parsed_mtp, &thr).is_empty());

    // Without MTP, detail line must not populate ms_per_round / avg_accept_len, and warm Prefill
    // tok/s must reflect actual uncached prefill rate rather than inflated logical input rate.
    let warm_streams = [
        mock_stream(start, 12, 2049, 2048),
        mock_stream(start, 12, 2049, 2048),
        mock_stream(start, 12, 2049, 2048),
        mock_stream(start, 12, 2049, 2048),
    ];
    let warm_decode = DecodeMetrics {
        ttft_min_s: 0.011,
        ttft_p50_s: 0.0115,
        ttft_s: 0.012,
        wall_total_s: 0.500,
        stream_seconds: 1.950,
        tpot_ms: 5.13,
        decode_tps: 778.7,
    };
    let warm_pm = compute_prefill_metrics(&warm_streams, warm_decode.ttft_s).unwrap();
    let detail =
        format_prefill_detail_line(BenchPrefixMode::Warm, &warm_pm, 4, 8192, warm_decode.ttft_s);
    let non_mtp_stdout = format!(
        "  total_ready_s   : 4.100 s\nTokens : [10, 20]\n{}\n{}\n",
        format_bench_table_row(2049, &warm_decode, &warm_pm, None),
        detail,
    );
    let parsed_non_mtp = parse_bench_output(&non_mtp_stdout);
    assert_eq!(parsed_non_mtp.rows.len(), 1);
    assert_eq!(parsed_non_mtp.rows[0].prefill_len, 2049);
    assert!((parsed_non_mtp.rows[0].prefill_tps - 333.3).abs() < 0.2);
    assert_eq!(parsed_non_mtp.rows[0].ms_per_round, None);
    assert_eq!(parsed_non_mtp.rows[0].avg_accept_len, None);
    assert!(detail.contains("mode=warm"));
    assert!(detail.contains("logical=8196"));
    assert!(detail.contains("new=4"));
    assert!(detail.contains("cached=8192"));
    assert!(detail.contains("actual_prefill_tps=333.3"));
    assert!(detail.contains("logical_input_tps=683000.0"));
    assert!(detail.contains("engine_new=4"));
    assert!(detail.contains("engine_cached=8192"));
    assert!(detail.contains("ttft=12.00ms"));
}

#[tokio::test]
async fn time_stream_captures_prompt_and_cached_tokens_from_channel() {
    let (tx, rx) = mpsc::unbounded_channel();
    let handle = GenerationHandle::from_channel(1, rx, CancellationToken::new());
    tx.send(TokenOutput {
        token_id: 11,
        text_delta: "a".to_string(),
        finish_reason: None,
        prompt_tokens: 2049,
        cached_tokens: 2048,
        completion_tokens: 1,
        logprob_info: None,
        matched_stop: None,
        telemetry: None,
    })
    .unwrap();
    tx.send(TokenOutput {
        token_id: 12,
        text_delta: "b".to_string(),
        finish_reason: Some(FinishReason::Length),
        prompt_tokens: 2049,
        cached_tokens: 2048,
        completion_tokens: 2,
        logprob_info: None,
        matched_stop: None,
        telemetry: None,
    })
    .unwrap();
    let timing = time_stream(handle).await.unwrap();
    assert_eq!(timing.prompt_tokens, 2049);
    assert_eq!(timing.cached_tokens, 2048);
    assert_eq!(timing.decoded, 1);
}

#[test]
fn rsi_0048_and_0049_full_formatted_bench_report_preserves_verify_ci_parser() {
    let start = Instant::now();
    let decode = DecodeMetrics {
        ttft_min_s: 0.0881,
        ttft_p50_s: 0.0900,
        ttft_s: 0.0921,
        wall_total_s: 0.612,
        stream_seconds: 0.520,
        tpot_ms: 8.25,
        decode_tps: 121.2,
    };
    let streams = [mock_stream(start, 92, 1024, 0)];
    let pm = compute_prefill_metrics(&streams, decode.ttft_s).unwrap();

    let kv = ResidentKvSummary {
        block_size: 16,
        planned_kv_blocks: 27_024,
        planned_kv_capacity_tokens: 432_368,
        usable_kv_blocks: 25_790,
        usable_kv_capacity_tokens: 412_640,
        limiting_rank: 0,
        graph_padding_blocks_excluded: 1,
        effective_max_context: 131_328,
        configured_max_concurrency: 16,
        kv_full_ctx_slots: 3,
        usable_gdn_slots: 16,
        prefix_gdn_slots: 12,
        ..ResidentKvSummary::default()
    };
    let (kv1, kv2) = format_kv_startup_lines(&kv);
    assert!(kv1.contains("25790 usable blocks = 412640 tokens"));
    assert!(kv1.contains("pre_load_est=27024 blocks = 432368 tokens"));
    assert!(kv2.contains("effective_max_ctx=131328 configured_max_conc=16 kv_full_ctx_slots=3"));
    assert!(
        kv2.contains("prefix_gdn_slots=12 warm_prefix_streams=12 (limited_by=gdn_prefix_slots)")
    );

    // Zero-proposed edge case prints draft_accept_rate=n/a.
    let empty_spec_line = format_spec_detail_line(&SpecTelemetryStats::default(), None);
    assert!(empty_spec_line.contains("draft_accept_rate=n/a"));

    let mut spec = SpecTelemetryStats {
        spec_batch_rounds: 16,
        spec_seq_rounds: 16,
        draft_proposed: 112,
        draft_accepted: 84,
        draft_delivered: 82,
        verified_tokens: 100,
        delivered_tokens: 98,
        trimmed_tokens: 2,
        rounds_by_k: [0, 0, 0, 0, 0, 0, 16, 0],
        spec_round_wall_us: 80_000,
        regular_decode_steps: 1,
        regular_decode_tokens: 1,
        regular_decode_wall_us: 1_500,
        ..SpecTelemetryStats::default()
    };
    spec.spec_active_batch_hist[1] = 16;
    spec.regular_decode_batch_hist[1] = 1;

    let spec_line = format_spec_detail_line(&spec, Some(31.50));
    assert!(spec_line.contains("draft_accept_rate=75.00%"));
    assert!(spec_line.contains("k_dist={7:16}"));
    assert!(spec_line.contains("trimmed=2"));

    let decode_line = format_decode_breakdown_line(&spec);
    assert!(decode_line.contains("spec_batch_rounds=16"));
    assert!(decode_line.contains("reg_steps=1 reg_delivered=1"));
    assert!(decode_line.contains("active_batch_hist={spec:{1:16},reg:{1:1}}"));

    let gpu_samples = [SpecGpuTimingSample {
        draft_us: Some(1_100.0),
        verify_us: Some(3_800.0),
        total_gpu_us: 4_900.0,
        wall_us: 5_050.0,
        active_batch: 1,
        active_k: 7,
        overlapped_with_lane: false,
        had_trim: false,
        fused_super_graph: false,
    }];
    let gpu_sum = SpecGpuTimingSummary::from_samples(&gpu_samples);
    let timing_line = format_spec_gpu_timing_line(&gpu_sum, &spec);
    assert!(timing_line.contains("draft_p50=1.10ms"));
    assert!(timing_line.contains("verify_p50=3.80ms"));
    assert!(timing_line.contains("gpu_round_p50=4.90ms"));
    let steady = SpecGpuTimingSummary::from_clean_full_width_samples(&gpu_samples, 1, Some(7));
    let steady_line = format_spec_gpu_steady_line(
        &steady,
        SteadyTimingMeta {
            target_width: 1,
            expected_k: Some(7),
            total_spec_rounds: gpu_samples.len() as u64,
            missing_samples: 0,
            regular_decode_steps: 0,
            early_stop: false,
        },
    );
    assert!(steady_line.contains("eligible=1/1 missing=0 reg_steps=0 early_stop=false"));
    assert!(steady_line.contains("wall_p50=5.05ms"));

    let final_stats = EngineStats {
        mtp_steps: 7,
        mtp_rounds: 16,
        mtp_accepted_tokens: 98,
        avg_accept_len: 6.125,
        spec: spec.clone(),
        ..EngineStats::default()
    };
    let mtp_summary = format_mtp_summary_line(&final_stats);
    assert!(mtp_summary.contains("draft_accept_rate=75.00%"));
    assert!(mtp_summary.contains("k_dist={7:16}"));

    let full_stdout = format!(
        "  total_ready_s   : 5.420 s\n{kv1}\n{kv2}\nTokens : [791, 6864, 315, 9822, 374]\n{}\n{}\n{spec_line}\n{decode_line}\n{timing_line}\n{mtp_summary}\n",
        format_bench_table_row(1024, &decode, &pm, Some((31.50, 6.13))),
        format_prefill_detail_line(BenchPrefixMode::Cold, &pm, 1024, 0, decode.ttft_s),
    );
    let parsed = parse_bench_output(&full_stdout);
    assert_eq!(parsed.ready_s, Some(5.42));
    assert_eq!(parsed.rows.len(), 1);
    assert_eq!(parsed.rows[0].prefill_len, 1024);
    assert_eq!(parsed.rows[0].ms_per_round, Some(31.50));
    assert_eq!(parsed.rows[0].avg_accept_len, Some(6.13));
    let thr = BenchGateThresholds {
        expected_token_prefix: vec![791, 6864, 315],
        max_ready_s: 10.0,
        min_decode_tps: Some(122.0),
        max_ms_per_round: Some(31.0),
        max_regression_pct: 3.0,
    };
    assert!(evaluate_bench_gates("qwen4", &parsed, &thr).is_empty());
}

fn mock_v100_32gb(id: i32) -> DeviceInfo {
    const GIB: u64 = 1024 * 1024 * 1024;
    DeviceInfo {
        device_id: id,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * GIB,
        free_vram_bytes: 31 * GIB,
        nvlink_peers_mask: 0,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".to_string(),
    }
}

#[test]
fn rsi_0055_bench_max_concurrency_parsing_validation_and_serve_plan_parity() {
    // 1. Default bench omits --max-concurrency and preserves concurrency.max(16).
    let def_c1 = Cli::try_parse_from(["onecat", "bench", "--model", "/m"]).unwrap();
    match def_c1.command {
        Commands::Bench {
            concurrency,
            max_concurrency,
            ..
        } => {
            assert_eq!(concurrency, 1);
            assert_eq!(max_concurrency, None);
            assert_eq!(
                resolve_bench_max_concurrency(concurrency, max_concurrency).unwrap(),
                16
            );
        }
        other => panic!("expected Bench, got {other:?}"),
    }
    assert_eq!(resolve_bench_max_concurrency(16, None).unwrap(), 16);
    assert_eq!(resolve_bench_max_concurrency(32, None).unwrap(), 32);

    // 2. Explicit --max-concurrency parses and enforces >= --concurrency.
    let c1_cap1 = Cli::try_parse_from([
        "onecat",
        "bench",
        "--model",
        "/m",
        "--concurrency",
        "1",
        "--max-concurrency",
        "1",
    ])
    .unwrap();
    match c1_cap1.command {
        Commands::Bench {
            concurrency,
            max_concurrency,
            ..
        } => {
            assert_eq!(concurrency, 1);
            assert_eq!(max_concurrency, Some(1));
            assert_eq!(
                resolve_bench_max_concurrency(concurrency, max_concurrency).unwrap(),
                1
            );
        }
        other => panic!("expected Bench, got {other:?}"),
    }
    assert_eq!(resolve_bench_max_concurrency(4, Some(8)).unwrap(), 8);
    let err = resolve_bench_max_concurrency(4, Some(2)).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("--max-concurrency (2)"));
    assert!(msg.contains("--concurrency (4)"));
    assert!(resolve_bench_max_concurrency(1, Some(0)).is_err());
    assert!(resolve_bench_max_concurrency(0, None).is_err());

    // 3. --max-context matches serve exactly (no +64 inflation) and rejects undersized caps.
    assert_eq!(resolve_bench_max_context(None, &[65536], 256).unwrap(), 0);
    assert_eq!(
        resolve_bench_max_context(Some(0), &[65536], 256).unwrap(),
        0
    );
    assert_eq!(
        resolve_bench_max_context(Some(66048), &[65536], 256).unwrap(),
        66048
    );
    assert_eq!(
        resolve_bench_max_context(Some(65792), &[65536], 256).unwrap(),
        65792
    );
    assert!(resolve_bench_max_context(Some(65536), &[65536], 256).is_err());
    assert!(resolve_bench_max_context(Some(8192), &[], 256).is_err());
    assert!(resolve_bench_max_context(Some(8192), &[1024], 1).is_err());

    // 4. Capacity parity: TP1 27B NVFP4 with --max-concurrency 1 matches serve bit-for-bit
    //    and reclaims massive GDN/KV headroom vs the legacy 16-slot floor.
    let q27 = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 248320,
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "mtp_num_hidden_layers": 1
        }
    }))
    .unwrap();
    let hw1 = vec![mock_v100_32gb(0)];
    for (kv_codec, max_ctx) in [
        (KvCodecKind::Fp16, 66_048usize),
        (KvCodecKind::Int8PerTokenHead, 131_584usize),
    ] {
        let serve_cfg = EngineConfig {
            tp_size: 1,
            max_context: max_ctx,
            max_concurrency: 1,
            prefill_chunk: 1024,
            kv_codec,
            mtp_steps: 4,
            spec_dynamic: false,
            ..EngineConfig::default()
        };
        let bench_c1_cfg = EngineConfig {
            max_concurrency: resolve_bench_max_concurrency(1, Some(1)).unwrap(),
            max_context: resolve_bench_max_context(Some(max_ctx), &[max_ctx - 512], 256).unwrap(),
            ..serve_cfg.clone()
        };
        let bench_def_cfg = EngineConfig {
            max_concurrency: resolve_bench_max_concurrency(1, None).unwrap(),
            ..bench_c1_cfg.clone()
        };
        let p_serve = SM70ExecutionPlan::resolve(&serve_cfg, &hw1, &q27).unwrap();
        let p_bench_c1 = SM70ExecutionPlan::resolve(&bench_c1_cfg, &hw1, &q27).unwrap();
        let p_bench_def = SM70ExecutionPlan::resolve(&bench_def_cfg, &hw1, &q27).unwrap();

        assert_eq!(p_bench_c1.max_concurrency, 1);
        assert_eq!(p_bench_c1.max_context, p_serve.max_context);
        assert_eq!(p_bench_c1.prefill_chunk, p_serve.prefill_chunk);
        assert_eq!(p_bench_c1.graph_buckets, p_serve.graph_buckets);
        assert_eq!(p_bench_c1.graph_buckets, vec![1]);
        assert_eq!(
            p_bench_c1.vram.gdn_state_bytes,
            p_serve.vram.gdn_state_bytes
        );
        assert_eq!(p_bench_c1.vram.num_kv_blocks, p_serve.vram.num_kv_blocks);
        assert_eq!(
            p_bench_c1.vram.kv_capacity_tokens,
            p_serve.vram.kv_capacity_tokens
        );
        assert!(p_bench_c1.vram.kv_capacity_tokens > p_bench_def.vram.kv_capacity_tokens);
        assert!(p_bench_c1.vram.gdn_state_bytes < p_bench_def.vram.gdn_state_bytes);

        // Startup report explicitly separates workload concurrency from resource concurrency cap,
        // and reports accurate speculative route metadata.
        let exp_line = format_bench_concurrency_line(1, p_bench_c1.max_concurrency, true);
        assert!(exp_line.contains("workload_concurrency=1"));
        assert!(exp_line.contains("resource_max_concurrency=1"));
        assert!(exp_line.contains("(explicit)"));
        let def_line = format_bench_concurrency_line(1, p_bench_def.max_concurrency, false);
        assert!(def_line.contains("workload_concurrency=1"));
        assert!(def_line.contains("resource_max_concurrency=16"));
        assert!(def_line.contains("default=max(concurrency,16)"));

        assert_eq!(format_bench_spec_tag(&p_bench_c1, 4), "mtp(k=4,fixed)");
        let spec_line = format_bench_spec_line(&p_bench_c1, 4);
        assert!(spec_line.contains("method=mtp"));
        assert!(spec_line.contains("policy=mtp_autoregressive"));
        assert!(spec_line.contains("mode=fixed"));
        assert_eq!(format_bench_spec_tag(&p_bench_c1, 0), "off");
        assert!(format_bench_spec_line(&p_bench_c1, 0).contains("off"));
    }
}

#[test]
fn decode_metrics_staggered_split_waves_and_seed() {
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let mk = |f, l, dec, p| StreamTiming {
        stream_idx: 0,
        first: at(f),
        last: at(l),
        decoded: dec,
        prompt_tokens: p,
        cached_tokens: 0,
        finish_reason: Some(FinishReason::Length),
    };
    let s2 = [mk(10, 110, 10, 128), mk(60, 260, 20, 128)];
    let m2 = decode_metrics(start, &s2).unwrap();
    assert!((m2.ttft_min_s - 0.01).abs() < 1e-9 && (m2.ttft_p50_s - 0.035).abs() < 1e-9);
    assert_eq!((m2.ttft_s, m2.decode_tps), (0.06, 120.0));
    assert!((m2.tpot_ms - 10.0).abs() < 1e-9 && decode_metrics(start, &[]).is_err());

    let s8 = [
        mk(6500, 7250, 127, 2048),
        mk(6560, 7300, 127, 2048),
        mk(6560, 7300, 127, 2048),
        mk(6560, 7300, 127, 2048),
        mk(9000, 9400, 127, 2048),
        mk(9700, 10200, 127, 2048),
        mk(9900, 10320, 127, 2048),
        mk(10100, 10380, 127, 2048),
    ];
    let m8 = decode_metrics(start, &s8).unwrap();
    assert!((m8.ttft_min_s - 6.5).abs() < 1e-9 && (m8.ttft_p50_s - 7.78).abs() < 1e-9);
    assert!((m8.ttft_s - 10.1).abs() < 1e-9 && (m8.wall_total_s - 10.38).abs() < 1e-9);
    assert_eq!(
        (median_sorted(&[1.0, 2.0, 9.0]), median_sorted(&[])),
        (2.0, 0.0)
    );
    assert_eq!(
        (derive_stream_seed(42, 0), derive_stream_seed(u64::MAX, 1)),
        (42, 0)
    );
}

#[tokio::test]
async fn rsi_0064_warmup_tolerates_natural_eos_but_fails_real_errors_and_formal_early_stop() {
    let mk_tok = |id, fr, comp| TokenOutput {
        token_id: id,
        text_delta: String::new(),
        finish_reason: fr,
        prompt_tokens: 64,
        cached_tokens: 0,
        completion_tokens: comp,
        logprob_info: None,
        matched_stop: None,
        telemetry: None,
    };

    // 1. Warmup stream stopping naturally on token 1 (e.g. Flash-Next EOS 248046) succeeds cleanly.
    let (tx, rx) = mpsc::unbounded_channel();
    tx.send(mk_tok(248046, Some(FinishReason::Stop), 1))
        .unwrap();
    let out = run_warmup_stream(
        3,
        GenerationHandle::from_channel(1, rx, CancellationToken::new()),
    )
    .await
    .unwrap();
    assert_eq!(
        out,
        WarmupStreamOutcome {
            stream_idx: 3,
            generated: 1,
            finish_reason: Some(FinishReason::Stop)
        }
    );
    let summary = format_warmup_summary(1, 3, &[out]);
    assert!(summary.contains("multi_step=0/1") && summary.contains("s3=1(Some(Stop))"));
    assert_eq!(
        (
            warmup_prompt_len(0),
            warmup_prompt_len(1),
            warmup_prompt_len(2)
        ),
        (64, 128, 256)
    );

    // 2. Real failures (CapacityExceeded / Cancelled / negative token) MUST still fail warmup.
    for fr in [
        FinishReason::Cancelled,
        FinishReason::CapacityExceeded,
        FinishReason::InternalError,
    ] {
        let (tx, rx) = mpsc::unbounded_channel();
        tx.send(mk_tok(-1, Some(fr), 0)).unwrap();
        let err = run_warmup_stream(
            2,
            GenerationHandle::from_channel(2, rx, CancellationToken::new()),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("warmup") && err.contains("stream[2]"),
            "err={err}"
        );
    }

    // 3. Formal timed stream ending at first token MUST fail with phase/index/finish diagnostics.
    let (tx, rx) = mpsc::unbounded_channel();
    tx.send(mk_tok(248046, Some(FinishReason::Stop), 1))
        .unwrap();
    let err = time_stream_indexed(
        32768,
        5,
        64,
        GenerationHandle::from_channel(3, rx, CancellationToken::new()),
    )
    .await
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("tier plen=32768")
            && err.contains("stream[5]")
            && err.contains("non-comparable"),
        "err={err}"
    );

    // 4. Formal timed stream that stops early (>1 token but < decode_steps) is marked NON-COMPARABLE.
    let now = Instant::now();
    let short_streams = [
        StreamTiming {
            stream_idx: 1,
            first: now,
            last: now + Duration::from_millis(50),
            decoded: 9,
            prompt_tokens: 32768,
            cached_tokens: 0,
            finish_reason: Some(FinishReason::Stop),
        },
        StreamTiming {
            stream_idx: 0,
            first: now,
            last: now + Duration::from_millis(100),
            decoded: 63,
            prompt_tokens: 32768,
            cached_tokens: 0,
            finish_reason: Some(FinishReason::Length),
        },
    ];
    let warn = format_early_stop_warning(32768, 64, &short_streams).unwrap();
    assert!(warn.contains("[NON-COMPARABLE]") && warn.contains("stream[1]:generated=10/64"));
    assert!(format_early_stop_warning(32768, 64, &short_streams[1..]).is_none());
}
