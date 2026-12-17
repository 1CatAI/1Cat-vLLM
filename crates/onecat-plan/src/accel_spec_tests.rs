// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for `.1cw` legacy drafter probing and Axis-5 routing consistency.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_ops::DeviceInfo;
use serde_json::json;

use super::{SpecAccelPolicy, pack_has_dflash2};
use crate::{EngineConfig, ModelConfig, SM70ExecutionPlan};

fn v100_32gb(idx: i32) -> DeviceInfo {
    DeviceInfo {
        device_id: idx,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * 1024 * 1024 * 1024,
        free_vram_bytes: 31 * 1024 * 1024 * 1024,
        nvlink_peers_mask: 0xF & !(1u32 << idx),
        p2p_peers_mask: 0xF & !(1u32 << idx),
        peer_atomic_mask: 0xF & !(1u32 << idx),
        can_map_host_memory: true,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".into(),
    }
}

fn hw4_v100() -> Vec<DeviceInfo> {
    (0..4).map(v100_32gb).collect()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "onecat_rsi0054_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Writes a valid 80-byte `.1cw` v1 header + minimal JSON tensor manifest.
fn write_minimal_onecw(path: &Path, tensor_names: &[&str]) {
    let tensors: Vec<_> = tensor_names.iter().map(|n| json!({ "name": n })).collect();
    let manifest = serde_json::to_vec(&json!({
        "format": "1cw-v1",
        "model_arch": "TestArch",
        "rank": 0,
        "world_size": 4,
        "tp_size": 4,
        "pp_size": 1,
        "arena_bytes": 4096,
        "data_bytes": 0,
        "tensors": tensors
    }))
    .unwrap();
    let manifest_offset: u64 = 80;
    let manifest_bytes: u64 = manifest.len() as u64;
    let data_offset: u64 = (manifest_offset + manifest_bytes).div_ceil(4096) * 4096;

    let mut hdr = [0u8; 80];
    hdr[0..8].copy_from_slice(b"1CW00001");
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&80u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&manifest_offset.to_le_bytes());
    hdr[24..32].copy_from_slice(&manifest_bytes.to_le_bytes());
    hdr[32..40].copy_from_slice(&data_offset.to_le_bytes());
    hdr[56..60].copy_from_slice(&0u32.to_le_bytes());
    hdr[60..64].copy_from_slice(&4u32.to_le_bytes());
    hdr[64..68].copy_from_slice(&4u32.to_le_bytes());
    hdr[68..72].copy_from_slice(&1u32.to_le_bytes());

    let mut out = Vec::with_capacity(80 + manifest.len());
    out.extend_from_slice(&hdr);
    out.extend_from_slice(&manifest);
    fs::write(path, out).unwrap();
}

fn write_qwen4_config(dir: &Path, num_layers: usize, mtp_layers: Option<usize>) {
    let mut text = json!({
        "model_type": "qwen4_moe_text",
        "vocab_size": 248320,
        "hidden_size": 2048,
        "intermediate_size": 4096,
        "num_hidden_layers": num_layers,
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
        "shared_expert_intermediate_size": 512
    });
    if let Some(n) = mtp_layers {
        text["mtp_num_hidden_layers"] = json!(n);
    }
    let cfg = json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "fp8"},
        "text_config": text
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
}

fn write_qwen35_dense_config(dir: &Path, mtp_layers: Option<usize>) {
    let mut text = json!({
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
        "linear_value_head_dim": 128
    });
    if let Some(n) = mtp_layers {
        text["mtp_num_hidden_layers"] = json!(n);
    }
    let cfg = json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": text
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
}

#[test]
fn legacy_dflash2_pack_without_pack_meta_resolves_k7_fixed_dynamic_and_disabled() {
    let hw4 = hw4_v100();
    let pack = TempDir::new("legacy_df7");
    write_qwen4_config(&pack.0, 40, Some(1));
    write_minimal_onecw(
        &pack.0.join("rank0.1cw"),
        &[
            "embed_tokens.weight",
            "dflash2.config_meta",
            "dflash2.fc.weight",
        ],
    );
    assert!(!pack.0.join("pack_meta.json").exists());
    assert!(pack_has_dflash2(&pack.0));

    // Also validate a read-only symlinked view without pack_meta.json (exact QA R25 repro).
    let link_view = TempDir::new("legacy_df7_symlink");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(pack.0.join("config.json"), link_view.0.join("config.json"))
            .unwrap();
        std::os::unix::fs::symlink(pack.0.join("rank0.1cw"), link_view.0.join("rank0.1cw"))
            .unwrap();
    }
    #[cfg(not(unix))]
    {
        fs::copy(pack.0.join("config.json"), link_view.0.join("config.json")).unwrap();
        fs::copy(pack.0.join("rank0.1cw"), link_view.0.join("rank0.1cw")).unwrap();
    }

    for dir in [&pack.0, &link_view.0] {
        // 1. Fixed K=7 (exact RSI-0054 attempt 2 / RSI-0051 failing command).
        let cfg_fixed = EngineConfig {
            model_path: dir.clone(),
            pack_dir: dir.clone(),
            tp_size: 4,
            mtp_steps: 7,
            spec_dynamic: false,
            ..EngineConfig::default()
        };
        let model_cfg = ModelConfig::from_engine_config(&cfg_fixed).unwrap();
        assert!(model_cfg.has_dflash2);
        let plan_fixed = SM70ExecutionPlan::resolve(&cfg_fixed, &hw4, &model_cfg).unwrap();
        assert_eq!(
            plan_fixed.accel.spec.policy,
            SpecAccelPolicy::DFlash2Parallel
        );
        assert!(plan_fixed.accel.spec.active);
        assert_eq!(plan_fixed.mtp_steps, 7);
        assert_eq!(plan_fixed.accel.spec_draft_steps, 7);
        assert!(!plan_fixed.spec_dynamic);
        assert!(
            plan_fixed
                .manifest_string()
                .contains("Spec: dflash2 (k=7, fixed)")
        );

        // 2. Dynamic K<=7.
        let cfg_dyn = EngineConfig {
            spec_dynamic: true,
            ..cfg_fixed.clone()
        };
        let plan_dyn = SM70ExecutionPlan::resolve(&cfg_dyn, &hw4, &model_cfg).unwrap();
        assert_eq!(plan_dyn.accel.spec.policy, SpecAccelPolicy::DFlash2Parallel);
        assert_eq!(plan_dyn.mtp_steps, 7);
        assert_eq!(plan_dyn.accel.spec_draft_steps, 7);
        assert!(plan_dyn.spec_dynamic);
        assert!(
            plan_dyn
                .manifest_string()
                .contains("Spec: dflash2 (k=7, dynamic)")
        );
        assert!(plan_dyn.accel.spec.reason.contains("dynamic K<=7"));

        // 3. Disabled (mtp_steps=0).
        let cfg_off = EngineConfig {
            mtp_steps: 0,
            ..cfg_fixed
        };
        let plan_off = SM70ExecutionPlan::resolve(&cfg_off, &hw4, &model_cfg).unwrap();
        assert_eq!(plan_off.accel.spec.policy, SpecAccelPolicy::None);
        assert!(!plan_off.accel.spec.active);
        assert_eq!(plan_off.mtp_steps, 0);
        assert_eq!(plan_off.accel.spec_draft_steps, 0);
        assert!(!plan_off.spec_dynamic);
    }
}

#[test]
fn partial_or_stale_pack_meta_never_masks_onecw_drafters() {
    let hw4 = hw4_v100();

    // 1. Partial pack_meta.json (`{"has_mtp": true}` without `has_dflash2`) + rank0.1cw with DFlash2.
    let partial = TempDir::new("partial_meta_df");
    write_qwen4_config(&partial.0, 40, Some(1));
    write_minimal_onecw(
        &partial.0.join("rank0.1cw"),
        &["dflash2.meta", "dflash2.fc.weight_packed"],
    );
    fs::write(
        partial.0.join("pack_meta.json"),
        serde_json::to_vec(&json!({ "has_mtp": true, "tp_size": 4 })).unwrap(),
    )
    .unwrap();
    let cfg = EngineConfig {
        model_path: partial.0.clone(),
        pack_dir: partial.0.clone(),
        tp_size: 4,
        mtp_steps: 7,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model = ModelConfig::from_engine_config(&cfg).unwrap();
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw4, &model).unwrap();
    assert!(pack_has_dflash2(&partial.0));
    assert_eq!(plan.accel.spec.policy, SpecAccelPolicy::DFlash2Parallel);
    assert_eq!(plan.mtp_steps, 7);
    assert_eq!(plan.accel.spec_draft_steps, 7);

    // 2. Stale pack_meta.json (`{"has_dflash2": false}`) overridden by actual rank0.1cw weights.
    fs::write(
        partial.0.join("pack_meta.json"),
        serde_json::to_vec(&json!({ "has_dflash2": false, "has_mtp": true })).unwrap(),
    )
    .unwrap();
    let model_stale = ModelConfig::from_engine_config(&cfg).unwrap();
    let plan_stale = SM70ExecutionPlan::resolve(&cfg, &hw4, &model_stale).unwrap();
    assert!(pack_has_dflash2(&partial.0));
    assert_eq!(
        plan_stale.accel.spec.policy,
        SpecAccelPolicy::DFlash2Parallel
    );
    assert_eq!(plan_stale.mtp_steps, 7);

    // 3. Partial pack_meta.json without rank0.1cw (`{"has_dflash2": false}` only) falls back to
    //    config.json per-field for `has_mtp`.
    let meta_only = TempDir::new("partial_meta_only");
    write_qwen4_config(&meta_only.0, 48, Some(1));
    fs::write(
        meta_only.0.join("pack_meta.json"),
        serde_json::to_vec(&json!({ "has_dflash2": false })).unwrap(),
    )
    .unwrap();
    let cfg_mo = EngineConfig {
        model_path: meta_only.0.clone(),
        pack_dir: meta_only.0.clone(),
        tp_size: 4,
        mtp_steps: 7,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model_mo = ModelConfig::from_engine_config(&cfg_mo).unwrap();
    let plan_mo = SM70ExecutionPlan::resolve(&cfg_mo, &hw4, &model_mo).unwrap();
    assert!(!pack_has_dflash2(&meta_only.0));
    assert_eq!(
        plan_mo.accel.spec.policy,
        SpecAccelPolicy::MtpAutoregressive
    );
    assert_eq!(plan_mo.mtp_steps, 5);
    assert!(plan_mo.accel.spec.reason.contains("48L"));
}

#[test]
fn legacy_mtp_only_coexisting_and_no_drafter_packs() {
    let hw4 = hw4_v100();

    // 1. Legacy MTP-only pack (no pack_meta.json, mtp.fc_embedding.weight present, no dflash2).
    let mtp_only = TempDir::new("legacy_mtp_only");
    write_qwen4_config(&mtp_only.0, 48, None);
    write_minimal_onecw(
        &mtp_only.0.join("rank0.1cw"),
        &["embed_tokens.weight", "mtp.fc_embedding.weight"],
    );
    assert!(!pack_has_dflash2(&mtp_only.0));
    let cfg_mtp = EngineConfig {
        model_path: mtp_only.0.clone(),
        pack_dir: mtp_only.0.clone(),
        tp_size: 4,
        mtp_steps: 4,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model_mtp = ModelConfig::from_engine_config(&cfg_mtp).unwrap();
    let plan_mtp = SM70ExecutionPlan::resolve(&cfg_mtp, &hw4, &model_mtp).unwrap();
    assert_eq!(
        plan_mtp.accel.spec.policy,
        SpecAccelPolicy::MtpAutoregressive
    );
    assert_eq!(plan_mtp.mtp_steps, 4);
    assert_eq!(plan_mtp.accel.spec_draft_steps, 4);

    // 2. Coexisting DFlash2 + MTP in rank0.1cw (no pack_meta.json): DFlash2 takes precedence.
    let both = TempDir::new("legacy_both");
    write_qwen35_dense_config(&both.0, Some(1));
    write_minimal_onecw(
        &both.0.join("rank0.1cw"),
        &[
            "embed_tokens.weight",
            "mtp.fc.weight",
            "dflash2.meta",
            "dflash2.fc.qweight",
        ],
    );
    assert!(pack_has_dflash2(&both.0));
    let cfg_both = EngineConfig {
        model_path: both.0.clone(),
        pack_dir: both.0.clone(),
        tp_size: 4,
        mtp_steps: 7,
        spec_dynamic: true,
        ..EngineConfig::default()
    };
    let model_both = ModelConfig::from_engine_config(&cfg_both).unwrap();
    let plan_both = SM70ExecutionPlan::resolve(&cfg_both, &hw4, &model_both).unwrap();
    assert_eq!(
        plan_both.accel.spec.policy,
        SpecAccelPolicy::DFlash2Parallel
    );
    assert_eq!(plan_both.mtp_steps, 7);
    assert_eq!(plan_both.accel.spec_draft_steps, 7);
    assert!(plan_both.spec_dynamic);

    // 3. Legacy pack with NO drafter weights at all (even when config.json sets mtp_num_hidden_layers=1).
    let none_pack = TempDir::new("legacy_no_drafter");
    write_qwen4_config(&none_pack.0, 40, Some(1));
    write_minimal_onecw(&none_pack.0.join("rank0.1cw"), &["embed_tokens.weight"]);
    assert!(!pack_has_dflash2(&none_pack.0));
    let cfg_none = EngineConfig {
        model_path: none_pack.0.clone(),
        pack_dir: none_pack.0.clone(),
        tp_size: 4,
        mtp_steps: 4,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model_none = ModelConfig::from_engine_config(&cfg_none).unwrap();
    let plan_none = SM70ExecutionPlan::resolve(&cfg_none, &hw4, &model_none).unwrap();
    assert_eq!(plan_none.accel.spec.policy, SpecAccelPolicy::None);
    assert!(!plan_none.accel.spec.active);
    assert_eq!(plan_none.mtp_steps, 0);
    assert_eq!(plan_none.accel.spec_draft_steps, 0);
}

#[test]
fn rsi0083_distinguishes_dflash2_selector_greedy_fallback_native_mtp_and_k0() {
    use crate::LmHeadAccelPolicy;

    let hw4 = hw4_v100();

    // 1. Flash-Next 48L DFlash2 WITH all three CandidateSelector tensors -> FullVocabQpnSelector.
    let sel_pack = TempDir::new("rsi83_df_selector");
    write_qwen4_config(&sel_pack.0, 48, Some(1));
    write_minimal_onecw(
        &sel_pack.0.join("rank0.1cw"),
        &[
            "embed_tokens.weight",
            "lm_head.weight",
            "dflash2.config_meta",
            "dflash2.fc.weight",
            "dflash2.candidate_selector.hidden_projection.weight",
            "dflash2.candidate_selector.predecessor_codebook",
            "dflash2.candidate_selector.successor_codebook",
        ],
    );
    for dynamic in [false, true] {
        let cfg = EngineConfig {
            model_path: sel_pack.0.clone(),
            pack_dir: sel_pack.0.clone(),
            tp_size: 4,
            mtp_steps: 7,
            spec_dynamic: dynamic,
            ..EngineConfig::default()
        };
        let model = ModelConfig::from_engine_config(&cfg).unwrap();
        let plan = SM70ExecutionPlan::resolve(&cfg, &hw4, &model).unwrap();
        assert_eq!(
            plan.accel.lm_head.policy,
            LmHeadAccelPolicy::FullVocabQpnSelector
        );
        assert!(plan.accel.lm_head.active);
        assert!(plan.accel.lm_head.reason.contains("CandidateSelector"));
        assert!(plan.accel.lm_head.reason.contains("full-vocab"));
        assert!(!plan.accel.lm_head.reason.contains("hot-vocab"));
    }

    // 2. K=0 on the same selector pack -> Fp16Sharded (never claims DFlash2/CandidateSelector).
    let cfg_k0 = EngineConfig {
        model_path: sel_pack.0.clone(),
        pack_dir: sel_pack.0.clone(),
        tp_size: 4,
        mtp_steps: 0,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model_k0 = ModelConfig::from_engine_config(&cfg_k0).unwrap();
    let plan_k0 = SM70ExecutionPlan::resolve(&cfg_k0, &hw4, &model_k0).unwrap();
    assert_eq!(plan_k0.accel.lm_head.policy, LmHeadAccelPolicy::Fp16Sharded);
    assert!(!plan_k0.accel.lm_head.reason.contains("CandidateSelector"));
    assert!(!plan_k0.accel.lm_head.reason.contains("DFlash2"));

    // 3. DFlash2 pack WITHOUT selector tensors (or incomplete) -> FullVocabQpn greedy fallback.
    let no_sel_pack = TempDir::new("rsi83_df_no_selector");
    write_qwen4_config(&no_sel_pack.0, 48, Some(1));
    write_minimal_onecw(
        &no_sel_pack.0.join("rank0.1cw"),
        &[
            "embed_tokens.weight",
            "lm_head.weight",
            "dflash2.config_meta",
            "dflash2.fc.weight",
            "dflash2.candidate_selector.hidden_projection.weight",
        ],
    );
    let cfg_nosel = EngineConfig {
        model_path: no_sel_pack.0.clone(),
        pack_dir: no_sel_pack.0.clone(),
        tp_size: 4,
        mtp_steps: 7,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model_nosel = ModelConfig::from_engine_config(&cfg_nosel).unwrap();
    let plan_nosel = SM70ExecutionPlan::resolve(&cfg_nosel, &hw4, &model_nosel).unwrap();
    assert_eq!(
        plan_nosel.accel.lm_head.policy,
        LmHeadAccelPolicy::FullVocabQpn
    );
    assert!(
        plan_nosel
            .accel
            .lm_head
            .reason
            .contains("no CandidateSelector weights")
    );
    assert!(!plan_nosel.accel.lm_head.reason.contains("hot-vocab"));

    // 4. Native MTP5 pack -> FullVocabQpn MTP draft (never claims CandidateSelector or DFlash2).
    let mtp_pack = TempDir::new("rsi83_native_mtp5");
    write_qwen4_config(&mtp_pack.0, 48, Some(1));
    write_minimal_onecw(
        &mtp_pack.0.join("rank0.1cw"),
        &["embed_tokens.weight", "lm_head.weight", "mtp.fc.weight"],
    );
    let cfg_mtp = EngineConfig {
        model_path: mtp_pack.0.clone(),
        pack_dir: mtp_pack.0.clone(),
        tp_size: 4,
        mtp_steps: 5,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model_mtp = ModelConfig::from_engine_config(&cfg_mtp).unwrap();
    let plan_mtp = SM70ExecutionPlan::resolve(&cfg_mtp, &hw4, &model_mtp).unwrap();
    assert_eq!(
        plan_mtp.accel.lm_head.policy,
        LmHeadAccelPolicy::FullVocabQpn
    );
    assert!(plan_mtp.accel.lm_head.reason.contains("MTP draft"));
    assert!(!plan_mtp.accel.lm_head.reason.contains("CandidateSelector"));
    assert!(!plan_mtp.accel.lm_head.reason.contains("hot-vocab"));
}
