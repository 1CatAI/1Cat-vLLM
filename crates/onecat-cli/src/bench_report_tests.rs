// SPDX-License-Identifier: Apache-2.0
// Unit tests for bench_report formatting (RSI-0048, RSI-0049 steady-state filter, RSI-0073 GDN).

use std::time::{Duration, Instant};

use onecat_engine::{
    ResidentKvSummary, SpecGpuTimingSample, SpecGpuTimingSummary, SpecRoundSample,
    SpecSteadySummary,
};

use super::{
    SteadyTimingMeta, compute_stream_overlap, format_kv_startup_lines, format_spec_gpu_steady_line,
    format_spec_steady_line, format_stream_concurrency_line,
};

#[test]
fn rsi_0049_stream_overlap_detects_disjoint_cold_waves_vs_warm_steady_state() {
    let base = Instant::now();
    let at = |ms| base + Duration::from_millis(ms);

    // 1. Disjoint cold waves (first 8 streams finish decoding at 500ms; next 8 start at 2000ms).
    let mut cold_c16 = Vec::new();
    for i in 0..8u64 {
        cold_c16.push((at(200 + i), at(500 + i)));
    }
    for i in 0..8u64 {
        cold_c16.push((at(2000 + i), at(2300 + i)));
    }
    let cold_ov = compute_stream_overlap(&cold_c16);
    assert_eq!(cold_ov.full_width_overlap_ms, 0.0);
    assert_eq!(cold_ov.max_concurrent_streams, 8);
    let cold_line =
        format_stream_concurrency_line(16, 200.0, 1100.0, 2007.0, 2307.0, cold_ov, 0, 0);
    assert!(cold_line.contains("full_width_overlap=0.00ms (no C16 steady-state window)"));
    assert!(cold_line.contains("max_stream_overlap=8"));
    assert!(cold_line.contains("full_width_decode_rounds(B>=16)=0 full_width_reg_rounds(B>=16)=0"));

    // 2. Overlapping warm streams (all 4 decode together during [110, 400] -> 290ms window).
    let warm_c4 = [
        (at(100), at(400)),
        (at(105), at(410)),
        (at(108), at(420)),
        (at(110), at(430)),
    ];
    let warm_ov = compute_stream_overlap(&warm_c4);
    assert!((warm_ov.full_width_overlap_ms - 290.0).abs() < 1e-6);
    assert_eq!(warm_ov.max_concurrent_streams, 4);
    let warm_line = format_stream_concurrency_line(4, 100.0, 106.5, 110.0, 430.0, warm_ov, 24, 1);
    assert!(warm_line.contains("full_width_overlap=290.00ms max_stream_overlap=4"));
    assert!(!warm_line.contains("no C4 steady-state window"));
    assert!(warm_line.contains("full_width_decode_rounds(B>=4)=24 full_width_reg_rounds(B>=4)=1"));

    // 3. Zero-width interval (single-token stream) embedded inside active streams must not reduce peak.
    let mixed = [(at(100), at(500)), (at(120), at(480)), (at(250), at(250))];
    let mixed_ov = compute_stream_overlap(&mixed);
    assert_eq!(mixed_ov.max_concurrent_streams, 2);
}

#[test]
fn rsi_0049_steady_line_reports_missing_samples_regular_steps_and_early_stop() {
    let samples = [
        SpecGpuTimingSample {
            draft_us: Some(1_000.0),
            verify_us: Some(11_000.0),
            total_gpu_us: 12_000.0,
            wall_us: 12_400.0,
            active_batch: 4,
            active_k: 7,
            overlapped_with_lane: false,
            had_trim: false,
            fused_super_graph: false,
        },
        // Tail trim round MUST be excluded from clean steady subset.
        SpecGpuTimingSample {
            draft_us: Some(1_100.0),
            verify_us: Some(15_000.0),
            total_gpu_us: 16_100.0,
            wall_us: 16_800.0,
            active_batch: 4,
            active_k: 7,
            overlapped_with_lane: false,
            had_trim: true,
            fused_super_graph: false,
        },
    ];
    let steady = SpecGpuTimingSummary::from_clean_full_width_samples(&samples, 4, Some(7));
    let line = format_spec_gpu_steady_line(
        &steady,
        SteadyTimingMeta {
            target_width: 4,
            expected_k: Some(7),
            total_spec_rounds: 3, // 1 missing GPU sample out of 3 spec batch rounds
            missing_samples: 1,
            regular_decode_steps: 2,
            early_stop: true,
        },
    );
    assert!(line.contains("width>=4 k=7 eligible=1/3 missing=1 reg_steps=2 early_stop=true"));
    assert!(line.contains("split=1 draft_p50=1.00ms draft_p95=1.00ms"));
    assert!(line.contains("verify_p50=11.00ms verify_p95=11.00ms"));
    assert!(line.contains("gpu_round_p50=12.00ms gpu_round_p95=12.00ms"));
    assert!(line.contains("wall_p50=12.40ms wall_p95=12.40ms wall_mean=12.40ms"));

    // Always-on zero-GPU-overhead `spec_steady` line separates full-width spec vs regular rounds.
    let rounds = [
        SpecRoundSample {
            wall_us: 16_800.0,
            active_batch: 2,
            active_k: 7,
            overlapped_with_lane: false,
            had_trim: false,
            proposed: 14,
            accepted: 12,
            delivered: 14,
        },
        SpecRoundSample {
            wall_us: 9_100.0,
            active_batch: 1,
            active_k: 7,
            overlapped_with_lane: false,
            had_trim: false,
            proposed: 7,
            accepted: 3,
            delivered: 4,
        },
    ];
    let cpu_steady = SpecSteadySummary::from_clean_full_width(&rounds, 2, Some(7));
    let cpu_line = format_spec_steady_line(
        &cpu_steady,
        SteadyTimingMeta {
            target_width: 2,
            expected_k: Some(7),
            total_spec_rounds: 2,
            missing_samples: 0,
            regular_decode_steps: 1,
            early_stop: false,
        },
        1,
        1,
    );
    assert!(cpu_line.contains("width>=2 k=7 eligible=1/2 full_width_spec=1 full_width_reg=1"));
    assert!(cpu_line.contains("accept_rate=85.71% avg_delivered=7.00 wall_p50=16.80ms"));
}

#[test]
fn rsi_0073_kv_startup_lines_report_hybrid_gdn_warm_prefix_ceiling() {
    let kv = ResidentKvSummary {
        block_size: 16,
        planned_kv_blocks: 30_000,
        planned_kv_capacity_tokens: 480_000,
        usable_kv_blocks: 29_514,
        usable_kv_capacity_tokens: 472_224,
        limiting_rank: 0,
        graph_padding_blocks_excluded: 1,
        effective_max_context: 262_144,
        configured_max_concurrency: 64,
        kv_full_ctx_slots: 1,
        usable_gdn_slots: 64,
        prefix_gdn_slots: 32,
        ..ResidentKvSummary::default()
    };
    let (_, kv2) = format_kv_startup_lines(&kv);
    assert!(
        kv2.contains("prefix_gdn_slots=32 warm_prefix_streams=32 (limited_by=gdn_prefix_slots)")
    );
}
