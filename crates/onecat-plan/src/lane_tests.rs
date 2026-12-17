// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for Dual-Profile Same-GPU Mini-PD `PrefillLanePlan`.

use super::*;

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn v100_80sm_dual_profile_partition_and_defaults() {
    let plan = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, true, 8, true);
    assert!(plan.enabled);
    assert_eq!(plan.disabled_reason, None);
    assert_eq!(plan.restricted_sms, 56);
    assert_eq!(plan.decode_reserved_sms(), 24);
    assert_eq!(plan.decode_heavy_sms, 32);
    assert_eq!(
        plan.decode_sms_for_tier(PrefillLaneTier::RestrictedDecodeHeavy),
        48
    );
    assert!(plan.has_decode_heavy_profile());
    assert_eq!(plan.full_sms, 80);
    assert_eq!(plan.min_prompt_tokens, 2048);
    assert_eq!(plan.chunk_restricted, 1024);
    assert_eq!(plan.chunk_decode_heavy, 1024);
    assert_eq!(plan.chunk_full, 2048);
    assert_eq!(plan.max_concurrent_jobs, 4);
    assert_eq!(
        plan.estimated_vram_reserve_bytes,
        LANE_ACTIVATION_SCRATCH_BYTES + LANE_COMM_STAGING_BYTES + LANE_CUBLAS_HANDLE_BYTES
    );
    assert!(!plan.should_offload(2047));
    assert!(plan.should_offload(2048));
}

#[test]
fn arch_granularity_rounding_sm80_and_sm90() {
    let a100 = PrefillLanePlan::resolve(108, 8, 0, 16 * GIB, 1, false, 4, true);
    assert!(a100.enabled && a100.restricted_sms == 76 && a100.decode_reserved_sms() == 32);
    assert_eq!(a100.decode_heavy_sms, 44);
    assert_eq!(
        a100.estimated_vram_reserve_bytes,
        LANE_ACTIVATION_SCRATCH_BYTES + LANE_CUBLAS_HANDLE_BYTES
    );
    let h100 = PrefillLanePlan::resolve(132, 9, 0, 32 * GIB, 4, true, 4, true);
    assert!(h100.enabled && h100.restricted_sms == 96 && h100.decode_reserved_sms() == 36);
    assert_eq!(h100.decode_heavy_sms, 56);
}

#[test]
fn auto_disables_on_low_vram() {
    let reserve =
        (LANE_ACTIVATION_SCRATCH_BYTES + LANE_COMM_STAGING_BYTES + LANE_CUBLAS_HANDLE_BYTES) as u64;
    let low = PrefillLanePlan::resolve(80, 7, 0, reserve + 2 * GIB - 1, 4, true, 4, true);
    assert!(!low.enabled);
    assert!(
        low.disabled_reason
            .as_deref()
            .is_some_and(|r| r.contains("free VRAM"))
    );
    let exact = PrefillLanePlan::resolve(80, 7, 0, reserve + 2 * GIB, 4, true, 4, true);
    assert!(exact.enabled && exact.disabled_reason.is_none());
}

#[test]
fn auto_disables_on_driver_concurrency_and_p2p() {
    let no_drv = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, true, 4, false);
    assert!(!no_drv.enabled);
    assert!(
        no_drv
            .disabled_reason
            .as_deref()
            .is_some_and(|r| r.contains("Green Context"))
    );
    let c1 = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, true, 1, true);
    assert!(!c1.enabled);
    assert!(
        c1.disabled_reason
            .as_deref()
            .is_some_and(|r| r.contains("max_concurrency"))
    );
    let no_p2p = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, false, 4, true);
    assert!(!no_p2p.enabled);
    assert!(
        no_p2p
            .disabled_reason
            .as_deref()
            .is_some_and(|r| r.contains("NVLink P2P"))
    );
}

#[test]
fn tier_selection_and_budgets() {
    let plan = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, true, 8, true);
    assert_eq!(plan.select_tier(0), PrefillLaneTier::Full);
    assert_eq!(plan.select_tier(1), PrefillLaneTier::Restricted);
    assert_eq!(plan.chunk_size_for_tier(PrefillLaneTier::Full), 2048);
    assert_eq!(plan.chunk_size_for_tier(PrefillLaneTier::Restricted), 1024);
    assert_eq!(
        plan.chunk_size_for_tier(PrefillLaneTier::RestrictedDecodeHeavy),
        1024
    );
    assert_eq!(plan.sms_for_tier(PrefillLaneTier::Full), 80);
    assert_eq!(plan.sms_for_tier(PrefillLaneTier::Restricted), 56);
    assert_eq!(
        plan.sms_for_tier(PrefillLaneTier::RestrictedDecodeHeavy),
        32
    );
    assert_eq!(plan.decode_sms_for_tier(PrefillLaneTier::Full), 0);
    assert_eq!(plan.decode_sms_for_tier(PrefillLaneTier::Restricted), 24);
    assert_eq!(
        plan.decode_sms_for_tier(PrefillLaneTier::RestrictedDecodeHeavy),
        48
    );
}

#[test]
fn qwen4_h2048_tp4_unlocks_32p_48d_and_16p_64d_dual_profiles() {
    let cfg = EngineConfig {
        tp_size: 4,
        max_concurrency: 16,
        ..EngineConfig::default()
    };
    let gpu = DeviceInfo {
        device_id: 0,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * GIB,
        free_vram_bytes: 20 * GIB,
        nvlink_peers_mask: 0b1110,
        p2p_peers_mask: 0b1110,
        peer_atomic_mask: 0b1110,
        can_map_host_memory: true,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".into(),
    };
    let qwen4_cfg = ModelConfig::from_json_value(&serde_json::json!({
        "architectures": ["Qwen4MoeForCausalLM"],
        "model_type": "qwen4_moe",
        "vocab_size": 248320,
        "hidden_size": 2048,
        "intermediate_size": 512,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 256,
        "num_experts": 256,
        "num_experts_per_tok": 8
    }))
    .expect("qwen4 config");
    let plan = PrefillLanePlan::resolve_for_plan(&cfg, &gpu, &qwen4_cfg, true, 12 * GIB);
    assert!(plan.enabled);
    assert_eq!(plan.restricted_sms, 32);
    assert_eq!(plan.decode_reserved_sms(), 48);
    assert_eq!(plan.decode_heavy_sms, 16);
    assert!(plan.has_decode_heavy_profile());
    assert_eq!(plan.chunk_restricted, 2048);
    assert_eq!(plan.chunk_decode_heavy, 1024);
    assert_eq!(plan.chunk_full, 4096);
    assert_eq!(plan.max_concurrent_jobs, 4);
    assert!(plan.summary_line().contains("32P/48D <-> 16P/64D"));
    assert!(
        plan.estimated_vram_reserve_bytes > 750 * 1024 * 1024,
        "expected Qwen4 4096 lane reserve > 750 MiB, got {} MiB",
        plan.estimated_vram_reserve_bytes / (1024 * 1024)
    );

    // Tighter VRAM (< 12 GiB) keeps chunk_full = 2048 and still unlocks chunk_restricted = 2048
    // / chunk_decode_heavy = 1024 on 32+ lane SMs at zero extra VRAM (already sized for 2048).
    let tight = PrefillLanePlan::resolve_for_plan(&cfg, &gpu, &qwen4_cfg, true, 8 * GIB);
    assert!(tight.enabled);
    assert_eq!(tight.chunk_full, 2048);
    assert_eq!(tight.chunk_restricted, 2048);
    assert_eq!(tight.chunk_decode_heavy, 1024);
    assert!(tight.estimated_vram_reserve_bytes < plan.estimated_vram_reserve_bytes);
    assert!(tight.estimated_vram_reserve_bytes > 400 * 1024 * 1024);

    // Explicit `prefill_chunk = 2048` caps `chunk_full` even on spacious 32 GiB GPUs.
    let cfg_cap = EngineConfig {
        prefill_chunk: 2048,
        ..cfg
    };
    let capped = PrefillLanePlan::resolve_for_plan(&cfg_cap, &gpu, &qwen4_cfg, true, 20 * GIB);
    assert!(capped.enabled);
    assert_eq!(capped.chunk_full, 2048);
}

#[test]
fn qwen35_dense_tp1_tp2_scales_lane_scratch_reserve() {
    let gpu = DeviceInfo {
        device_id: 0,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * GIB,
        free_vram_bytes: 28 * GIB,
        nvlink_peers_mask: 0b1110,
        p2p_peers_mask: 0b1110,
        peer_atomic_mask: 0b1110,
        can_map_host_memory: true,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".into(),
    };
    let mut layer_types = Vec::with_capacity(64);
    for i in 0..64 {
        layer_types.push(if (i + 1) % 4 == 0 {
            "full_attention"
        } else {
            "linear_attention"
        });
    }
    let q27_cfg = ModelConfig::from_json_value(&serde_json::json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": 248320,
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "layer_types": layer_types,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128
        }
    }))
    .expect("qwen35 27b config");
    let cfg_tp4 = EngineConfig {
        tp_size: 4,
        max_concurrency: 16,
        ..EngineConfig::default()
    };
    // 4x16GB V100 (~7.65 GiB post-weight free): MUST keep chunk_full = 2048 for KV budget.
    let free_16gb = 7 * GIB + 665 * 1024 * 1024;
    let plan_16gb = PrefillLanePlan::resolve_for_plan(&cfg_tp4, &gpu, &q27_cfg, true, free_16gb);
    assert!(plan_16gb.enabled);
    assert_eq!(plan_16gb.restricted_sms, 56);
    assert_eq!(plan_16gb.decode_heavy_sms, 32);
    assert_eq!(plan_16gb.chunk_full, 2048);
    assert_eq!(plan_16gb.chunk_restricted, 1024);
    assert_eq!(plan_16gb.max_concurrent_jobs, 4);
    assert!(plan_16gb.estimated_vram_reserve_bytes < 512 * 1024 * 1024);

    // 4x32GB V100 (~22 GiB post-weight free): unlocks chunk_full = 4096 with scaled reserve.
    let plan_32gb = PrefillLanePlan::resolve_for_plan(&cfg_tp4, &gpu, &q27_cfg, true, 22 * GIB);
    assert!(plan_32gb.enabled);
    assert_eq!(plan_32gb.restricted_sms, 56);
    assert_eq!(plan_32gb.decode_heavy_sms, 32);
    assert_eq!(plan_32gb.chunk_full, 4096);
    assert_eq!(plan_32gb.chunk_restricted, 2048);
    assert_eq!(plan_32gb.chunk_decode_heavy, 1024);
    assert_eq!(plan_32gb.max_concurrent_jobs, 8);
    assert!(plan_32gb.estimated_vram_reserve_bytes > 600 * 1024 * 1024);

    let cfg_tp2 = EngineConfig {
        tp_size: 2,
        max_concurrency: 8,
        ..EngineConfig::default()
    };
    let plan_tp2 = PrefillLanePlan::resolve_for_plan(&cfg_tp2, &gpu, &q27_cfg, true, 12 * GIB);
    assert!(plan_tp2.enabled);
    assert_eq!(plan_tp2.chunk_full, 4096);
    assert!(
        plan_tp2.estimated_vram_reserve_bytes > 500 * 1024 * 1024,
        "expected TP=2 27B lane reserve > 500 MiB, got {} MiB",
        plan_tp2.estimated_vram_reserve_bytes / (1024 * 1024)
    );
    let cfg_tp1 = EngineConfig {
        tp_size: 1,
        max_concurrency: 8,
        ..EngineConfig::default()
    };
    let plan_tp1 = PrefillLanePlan::resolve_for_plan(&cfg_tp1, &gpu, &q27_cfg, true, 12 * GIB);
    assert!(plan_tp1.enabled);
    assert_eq!(plan_tp1.chunk_full, 4096);
    assert!(
        plan_tp1.estimated_vram_reserve_bytes > 900 * 1024 * 1024,
        "expected TP=1 27B lane reserve > 900 MiB, got {} MiB",
        plan_tp1.estimated_vram_reserve_bytes / (1024 * 1024)
    );
    // Tight single-GPU free VRAM disables the lane instead of OOMing.
    let tight_tp1 =
        PrefillLanePlan::resolve_for_plan(&cfg_tp1, &gpu, &q27_cfg, true, 2500 * 1024 * 1024);
    assert!(!tight_tp1.enabled);
}

#[test]
fn flash_next_48l_32gb_unlocks_32p_48d_and_16p_64d_dual_profiles() {
    let cfg = EngineConfig {
        tp_size: 4,
        max_concurrency: 16,
        ..EngineConfig::default()
    };
    let gpu_32gb = DeviceInfo {
        device_id: 0,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * GIB,
        free_vram_bytes: 31 * GIB,
        nvlink_peers_mask: 0b1110,
        p2p_peers_mask: 0b1110,
        peer_atomic_mask: 0b1110,
        can_map_host_memory: true,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".into(),
    };
    let flash_cfg = ModelConfig::from_json_value(&serde_json::json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "vocab_size": 248320,
        "hidden_size": 2560,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "num_hidden_layers": 48,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "num_experts": 512,
        "num_experts_per_tok": 10
    }))
    .expect("flash-next config");
    let plan = PrefillLanePlan::resolve_for_plan(&cfg, &gpu_32gb, &flash_cfg, true, 6 * GIB);
    assert!(plan.enabled);
    assert_eq!(plan.chunk_full, 4096);
    assert_eq!(plan.chunk_restricted, 2048);
    assert_eq!(plan.chunk_decode_heavy, 1024);
    assert_eq!(plan.restricted_sms, 32);
    assert_eq!(plan.decode_reserved_sms(), 48);
    assert_eq!(plan.decode_heavy_sms, 16);
    assert!(plan.has_decode_heavy_profile());
    assert!(plan.summary_line().contains("32P/48D <-> 16P/64D"));
}

#[test]
fn non_nvlink_pcie_and_host_mapped_unlock_mini_pd_with_staging_savings() {
    let cfg = EngineConfig {
        tp_size: 4,
        max_concurrency: 16,
        ..EngineConfig::default()
    };
    let gpu = DeviceInfo {
        device_id: 0,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * GIB,
        free_vram_bytes: 28 * GIB,
        nvlink_peers_mask: 0,
        p2p_peers_mask: 0,
        peer_atomic_mask: 0,
        can_map_host_memory: true,
        ecc_uncorrected: 0,
        name: "Tesla V100-PCIE-32GB".into(),
    };
    let qwen4_cfg = ModelConfig::from_json_value(&serde_json::json!({
        "architectures": ["Qwen4MoeForCausalLM"],
        "model_type": "qwen4_moe",
        "vocab_size": 248320,
        "hidden_size": 2048,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "num_experts": 256,
        "num_experts_per_tok": 8
    }))
    .expect("qwen4 config");

    let pcie_p2p =
        PrefillLanePlan::resolve_for_plan_with_comm(&cfg, &gpu, &qwen4_cfg, true, true, 12 * GIB);
    let host_mapped =
        PrefillLanePlan::resolve_for_plan_with_comm(&cfg, &gpu, &qwen4_cfg, true, false, 12 * GIB);
    assert!(pcie_p2p.enabled);
    assert!(host_mapped.enabled);
    assert_eq!(
        pcie_p2p.estimated_vram_reserve_bytes - host_mapped.estimated_vram_reserve_bytes,
        LANE_COMM_STAGING_BYTES
    );
}
