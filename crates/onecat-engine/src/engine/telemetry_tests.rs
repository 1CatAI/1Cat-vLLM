// SPDX-License-Identifier: Apache-2.0
// Unit tests for RSI-0048 (post-load resident KV reconciliation) and RSI-0049 (per-tier
// speculative vs regular decode accounting, draft acceptance bounds, and GPU timing summary).

use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_ops::DeviceInfo;
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan, SPEC_VERIFY_K_CEIL};

use super::{
    ResidentKvSummary, SpecGpuTimingSample, SpecGpuTimingSummary, SpecRoundSample,
    SpecSteadySummary, SpecTelemetryStats, percentile_sorted,
};

fn mock_v100_16gb(id: i32) -> DeviceInfo {
    let gib = 1024u64 * 1024 * 1024;
    DeviceInfo {
        device_id: id,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 16 * gib,
        free_vram_bytes: 15 * gib,
        nvlink_peers_mask: 0b1111 & !(1u32 << id),
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-16GB".to_string(),
    }
}

fn mock_qwen4_plan_16gb() -> SM70ExecutionPlan {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp = std::env::temp_dir().join(format!(
        "onecat_telemetry_test_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    fs::write(
        tmp.join("config.json"),
        r#"{
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            "text_config": {
                "model_type": "qwen4_moe_text",
                "vocab_size": 248320,
                "hidden_size": 2048,
                "intermediate_size": 4096,
                "num_hidden_layers": 40,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "full_attention_interval": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "eos_token_id": 248044
            }
        }"#,
    )
    .unwrap();
    let model = ModelConfig::from_model_dir(&tmp).unwrap();
    let _ = fs::remove_dir_all(&tmp);
    let cfg = EngineConfig {
        tp_size: 4,
        max_concurrency: 16,
        max_context: 131_328,
        ..EngineConfig::default()
    };
    let hw: Vec<DeviceInfo> = (0..4).map(mock_v100_16gb).collect();
    SM70ExecutionPlan::resolve(&cfg, &hw, &model).unwrap()
}

#[test]
fn rsi_0048_resident_kv_summary_reconciles_16gb_limiting_rank_and_full_ctx_slots() {
    let mut plan = mock_qwen4_plan_16gb();
    plan.vram.num_kv_blocks = 27_024;
    plan.vram.kv_capacity_tokens = 432_368;
    plan.max_context = 131_328;
    plan.max_concurrency = 16;

    // Reproduce exact QA 4x16GB numbers: post-load usable = 25790 blocks * 16 = 412,640 tokens
    // with rank 2 as the limiting rank -> kv_full_ctx_slots = 412640 / 131328 = 3 (< conc 16).
    let per_rank = vec![25_812, 25_804, 25_790, 25_810];
    let summary = ResidentKvSummary::from_post_load(&plan, 25_790, 2, per_rank.clone(), 16, 48);

    assert_eq!(summary.block_size, 16);
    assert_eq!(summary.planned_kv_blocks, 27_024);
    assert_eq!(summary.planned_kv_capacity_tokens, 432_368);
    assert_eq!(summary.usable_kv_blocks, 25_790);
    assert_eq!(summary.usable_kv_capacity_tokens, 412_640);
    assert_eq!(summary.limiting_rank, 2);
    assert_eq!(summary.graph_padding_blocks_excluded, 1);
    assert_eq!(summary.effective_max_context, 131_328);
    assert_eq!(summary.configured_max_concurrency, 16);
    assert_eq!(summary.kv_full_ctx_slots, 3);
    assert_eq!(summary.per_rank_usable_kv_blocks, per_rank);

    let line = summary.summary_line();
    assert!(line.contains("resident usable_blocks=25790 capacity_tokens=412640"));
    assert!(line.contains("limiting_rank=2, excl_graph_padding_blocks=1"));
    assert!(line.contains("pre_load_est=27024 blocks (432368 tokens)"));
    assert!(line.contains("effective_max_ctx=131328"));
    assert!(line.contains("configured_max_conc=16"));
    assert!(line.contains("kv_full_ctx_slots=3"));
}

#[test]
fn rsi_0049_spec_telemetry_delta_fixed_and_dynamic_k_rates_never_exceed_100pct() {
    let empty = SpecTelemetryStats::default();
    assert_eq!(empty.draft_accept_rate(), None);
    assert_eq!(empty.draft_delivered_rate(), None);
    assert_eq!(empty.avg_verified_len(), None);
    assert_eq!(empty.avg_delivered_len(), None);
    assert_eq!(empty.spec_batch_wall_ms(), None);
    assert_eq!(empty.regular_step_wall_ms(), None);
    assert_eq!(empty.format_k_dist(), "{}");
    assert_eq!(
        SpecTelemetryStats::format_batch_hist(&empty.spec_active_batch_hist),
        "{}"
    );

    let mut before = SpecTelemetryStats::default();
    before.record_spec_batch(1, 7, 1, 7, 5, 5, 6, 6, 4_500);
    before.record_regular_decode_step(1, 1, 1_200);

    let mut after = before.clone();
    // Batch 1 (B=16, K=7): full draft accept (j=7 -> 8 verified tokens/seq = 128 verified,
    // 112/112 drafts accepted => 100.0% accept rate even though avg_verified_len=8.0 > K=7!).
    after.record_spec_batch(16, 7, 16, 112, 112, 112, 128, 128, 18_000);
    // Batch 2 (B=4, dynamic K=3): partial accept + EOS/budget trim (proposed=12, accepted=9,
    // verified=13, delivered=7, draft_delivered=5 -> trimmed=6).
    after.record_spec_batch(4, 3, 4, 12, 9, 5, 13, 7, 9_000);
    // Regular non-speculative fallback step (B=2, 2 tokens).
    after.record_regular_decode_step(2, 2, 2_400);
    // Extra large batch (>64) goes into overflow bin 0.
    after.record_regular_decode_step(80, 80, 6_000);

    let d = after.delta(&before);
    assert_eq!(d.spec_batch_rounds, 2);
    assert_eq!(d.spec_seq_rounds, 20);
    assert_eq!(d.draft_proposed, 124);
    assert_eq!(d.draft_accepted, 121);
    assert_eq!(d.draft_delivered, 117);
    assert_eq!(d.verified_tokens, 141);
    assert_eq!(d.delivered_tokens, 135);
    assert_eq!(d.trimmed_tokens, 6);
    assert_eq!(d.regular_decode_steps, 2);
    assert_eq!(d.regular_decode_tokens, 82);

    let accept_rate = d.draft_accept_rate().unwrap();
    let delivered_rate = d.draft_delivered_rate().unwrap();
    assert!((accept_rate - (121.0 / 124.0)).abs() < 1e-12);
    assert!(accept_rate <= 1.0);
    assert!((delivered_rate - (117.0 / 124.0)).abs() < 1e-12);
    assert!(delivered_rate <= accept_rate);
    assert!((d.avg_verified_len().unwrap() - (141.0 / 20.0)).abs() < 1e-12);
    assert!((d.avg_delivered_len().unwrap() - (135.0 / 20.0)).abs() < 1e-12);
    assert!((d.spec_batch_wall_ms().unwrap() - 13.5).abs() < 1e-12);
    assert!((d.regular_step_wall_ms().unwrap() - 4.2).abs() < 1e-12);

    assert_eq!(d.format_k_dist(), "{3:4,7:16}");
    assert_eq!(
        SpecTelemetryStats::format_batch_hist(&d.spec_active_batch_hist),
        "{4:1,16:1}"
    );
    assert_eq!(
        SpecTelemetryStats::format_batch_hist(&d.regular_decode_batch_hist),
        "{2:1,>64:1}"
    );
    // Full-width rounds at B >= 16: 1 spec (B=16) + 1 regular (B=80) = 2.
    assert_eq!(d.full_width_decode_rounds(16), 2);
    assert_eq!(d.full_width_decode_rounds(32), 1);
    assert_eq!(d.full_width_decode_rounds(0), 0);
}

#[test]
fn rsi_0049_gpu_timing_summary_computes_p50_p95_split_fused_and_lane_overlap() {
    assert_eq!(percentile_sorted(&[], 0.50), None);
    let empty = SpecGpuTimingSummary::from_samples(&[]);
    assert_eq!(empty.samples, 0);
    assert_eq!(empty.draft_p50_ms, None);
    assert_eq!(empty.gpu_round_p50_ms, None);

    // Split DFlash2 samples + 1 fused MTP4 sample + 1 NaN sample filtered cleanly.
    let samples = vec![
        SpecGpuTimingSample {
            draft_us: Some(1_100.0),
            verify_us: Some(3_400.0),
            total_gpu_us: 4_500.0,
            wall_us: 4_650.0,
            active_batch: 1,
            active_k: 7,
            overlapped_with_lane: false,
            had_trim: false,
            fused_super_graph: false,
        },
        SpecGpuTimingSample {
            draft_us: Some(1_200.0),
            verify_us: Some(3_600.0),
            total_gpu_us: 4_800.0,
            wall_us: 5_000.0,
            active_batch: 4,
            active_k: 7,
            overlapped_with_lane: true,
            had_trim: false,
            fused_super_graph: false,
        },
        SpecGpuTimingSample {
            draft_us: Some(1_500.0),
            verify_us: Some(4_500.0),
            total_gpu_us: 6_000.0,
            wall_us: 6_200.0,
            active_batch: 4,
            active_k: 7,
            overlapped_with_lane: true,
            had_trim: false,
            fused_super_graph: false,
        },
        SpecGpuTimingSample {
            draft_us: None,
            verify_us: None,
            total_gpu_us: 9_200.0,
            wall_us: 9_400.0,
            active_batch: 1,
            active_k: 4,
            overlapped_with_lane: false,
            had_trim: false,
            fused_super_graph: true,
        },
        SpecGpuTimingSample {
            draft_us: Some(f32::NAN),
            verify_us: Some(1_000.0),
            total_gpu_us: f32::NAN,
            wall_us: 0.0,
            active_batch: 1,
            active_k: 4,
            overlapped_with_lane: false,
            had_trim: false,
            fused_super_graph: false,
        },
    ];

    let s = SpecGpuTimingSummary::from_samples(&samples);
    assert_eq!(s.samples, 5);
    assert_eq!(s.split_samples, 3);
    assert_eq!(s.fused_samples, 1);
    assert_eq!(s.lane_overlap_samples, 2);
    assert!((s.draft_p50_ms.unwrap() - 1.2).abs() < 1e-6);
    assert!((s.draft_p95_ms.unwrap() - 1.5).abs() < 1e-6);
    assert!((s.verify_p50_ms.unwrap() - 3.6).abs() < 1e-6);
    assert!((s.verify_p95_ms.unwrap() - 4.5).abs() < 1e-6);
    // round_ms sorted: [4.5, 4.8, 6.0, 9.2], idx(0.50)=round(1.5)=2 -> 6.0, idx(0.95)=round(2.85)=3 -> 9.2.
    assert!((s.gpu_round_p50_ms.unwrap() - 6.0).abs() < 1e-6);
    assert!((s.gpu_round_p95_ms.unwrap() - 9.2).abs() < 1e-6);
}

#[test]
fn rsi_0049_clean_full_width_filter_excludes_tail_trim_k_mismatch_and_lane_overlap() {
    let mk = |b: u16, k: u8, d: f32, v: f32, w: f32, ov: bool, trim: bool| SpecGpuTimingSample {
        draft_us: Some(d),
        verify_us: Some(v),
        total_gpu_us: d + v,
        wall_us: w,
        active_batch: b,
        active_k: k,
        overlapped_with_lane: ov,
        had_trim: trim,
        fused_super_graph: false,
    };
    let samples = vec![
        mk(4, 7, 1_500.0, 11_700.0, 13_400.0, false, false), // clean full-width #1
        mk(4, 7, 1_520.0, 11_800.0, 13_500.0, false, false), // clean full-width #2
        mk(4, 7, 1_550.0, 11_900.0, 13_600.0, false, true),  // excluded: trimmed tail
        mk(2, 7, 1_100.0, 8_100.0, 9_300.0, false, false),   // excluded: partial width B=2
        mk(4, 5, 1_300.0, 10_000.0, 11_500.0, false, false), // excluded: K mismatch
        mk(4, 7, 1_600.0, 18_000.0, 19_800.0, true, false),  // excluded: in-flight lane overlap
    ];
    let fw = SpecGpuTimingSummary::from_clean_full_width_samples(&samples, 4, Some(7));
    assert_eq!(fw.samples, 2);
    assert_eq!(fw.split_samples, 2);
    assert!((fw.verify_p50_ms.unwrap() - 11.8).abs() < 1e-6);
    assert!((fw.wall_mean_ms.unwrap() - 13.45).abs() < 1e-6);

    // Separate full-width speculative vs regular counts (RSI-0049 R30: 85 spec + 1 reg at B=2).
    let mut stats = SpecTelemetryStats::default();
    stats.spec_active_batch_hist[1] = 1;
    stats.spec_active_batch_hist[2] = 85;
    stats.regular_decode_batch_hist[2] = 1;
    assert_eq!(stats.full_width_spec_rounds(2), 85);
    assert_eq!(stats.full_width_reg_rounds(2), 1);
    assert_eq!(stats.full_width_decode_rounds(2), 86);

    // Always-on zero-GPU-overhead SpecSteadySummary excludes narrow/trimmed/lane-overlap rounds.
    let rounds = vec![
        SpecRoundSample {
            wall_us: 16_000.0,
            active_batch: 2,
            active_k: 7,
            overlapped_with_lane: false,
            had_trim: false,
            proposed: 14,
            accepted: 12,
            delivered: 14,
        },
        SpecRoundSample {
            wall_us: 17_000.0,
            active_batch: 2,
            active_k: 7,
            overlapped_with_lane: false,
            had_trim: false,
            proposed: 14,
            accepted: 14,
            delivered: 16,
        },
        SpecRoundSample {
            wall_us: 25_000.0,
            active_batch: 2,
            active_k: 7,
            overlapped_with_lane: true,
            had_trim: false,
            proposed: 14,
            accepted: 14,
            delivered: 16,
        },
        SpecRoundSample {
            wall_us: 11_000.0,
            active_batch: 1,
            active_k: 7,
            overlapped_with_lane: false,
            had_trim: true,
            proposed: 7,
            accepted: 2,
            delivered: 2,
        },
    ];
    let st = SpecSteadySummary::from_clean_full_width(&rounds, 2, Some(7));
    assert_eq!(st.total_samples, 4);
    assert_eq!(st.eligible_rounds, 2);
    assert_eq!(st.lane_overlap_rounds, 1);
    assert_eq!(st.trimmed_rounds, 1);
    assert!((st.clean_accept_rate().unwrap() - (26.0 / 28.0)).abs() < 1e-9);
    assert!((st.clean_avg_delivered().unwrap() - 7.5).abs() < 1e-9);
    assert!((st.wall_mean_ms.unwrap() - 16.5).abs() < 1e-6);
}

#[test]
fn rsi_0073_resident_kv_summary_reports_warm_prefix_streams_ceiling() {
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
        usable_gdn_slots: 328,
        prefix_gdn_slots: 32,
        per_rank_usable_kv_blocks: vec![29_514; 4],
    };
    assert_eq!(kv.warm_prefix_streams(), 32);
    assert_eq!(kv.warm_prefix_limited_by(), "gdn_prefix_slots");
    let line = kv.summary_line();
    assert!(line.contains("prefix_gdn_slots=32"));
    assert!(line.contains("warm_prefix_streams=32 (gdn_prefix_slots)"));
}

#[test]
fn spec_telemetry_delta_keeps_rounds_wider_than_the_model_drafter() {
    let before = SpecTelemetryStats::default();
    let mut now = before.clone();
    for k in 1..=SPEC_VERIFY_K_CEIL {
        now.rounds_by_k[k - 1] = k as u64;
        now.batch_rounds_by_k[k - 1] = 2 * k as u64;
    }
    let delta = now.delta(&before);
    assert_eq!(delta.rounds_by_k, now.rounds_by_k);
    assert_eq!(delta.batch_rounds_by_k, now.batch_rounds_by_k);
    assert!(delta.format_k_dist().contains("15:15"));
}
