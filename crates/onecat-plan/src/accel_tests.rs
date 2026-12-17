// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for Unified Acceleration Path Management Center (`accel.rs`).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;

use super::*;
use crate::SM70ExecutionPlan;

const GIB: u64 = 1024 * 1024 * 1024;

fn make_v100(id: i32, nvlink_mask: u32) -> DeviceInfo {
    DeviceInfo {
        device_id: id,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * GIB,
        free_vram_bytes: 31 * GIB,
        nvlink_peers_mask: nvlink_mask,
        p2p_peers_mask: nvlink_mask,
        peer_atomic_mask: nvlink_mask,
        can_map_host_memory: true,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".to_string(),
    }
}

fn full_mesh_v100s(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    (0..n as i32)
        .map(|id| make_v100(id, all_bits & !(1u32 << id)))
        .collect()
}

#[test]
fn resolves_qwen35_nvfp4_tp4_full_acceleration() {
    let hw4 = full_mesh_v100s(4);
    let cfg = EngineConfig {
        tp_size: 4,
        mtp_steps: 4,
        ..EngineConfig::default()
    };
    let model = ModelConfig::from_json_value(&json!({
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

    let profile = AccelerationRegistry::resolve(&cfg, &hw4, &model);
    assert_eq!(profile.gemm.policy, GemmAccelPolicy::Nvfp4Qpn2DirectPush);
    assert!(profile.gemm.active);
    assert_eq!(profile.moe.policy, MoeAccelPolicy::None);
    assert!(!profile.moe.active);
    assert_eq!(profile.lm_head.policy, LmHeadAccelPolicy::BoundedW8A8);
    assert!(profile.lm_head.active);
    assert_eq!(
        profile.lm_head_top1.policy,
        LmHeadTop1Policy::P2pLl1HopTop1x
    );
    assert!(profile.lm_head_top1.active);
    assert_eq!(profile.comm.policy, CommAccelPolicy::DirectPushArRmsNorm);
    assert!(profile.comm.active);
    assert_eq!(profile.spec.policy, SpecAccelPolicy::MtpAutoregressive);
    assert!(profile.spec.active);
    assert_eq!(profile.spec_draft_steps, 4);

    let plan = SM70ExecutionPlan::resolve(&cfg, &hw4, &model).unwrap();
    assert_eq!(plan.accel, profile);
    let summary = plan.format_summary();
    assert!(summary.contains("SM70 Acceleration Matrix"));
    assert!(summary.contains("nvfp4_qpn2_direct_push"));
    assert!(summary.contains("bounded_w8a8"));
    assert!(summary.contains("direct_push_ar_rmsnorm"));
    assert!(summary.contains("mtp_autoregressive"));
    assert_eq!(format!("{plan}"), summary);
}

#[test]
fn resolves_qwen4_moe_fp8_tp4_acceleration() {
    let hw4 = full_mesh_v100s(4);
    let cfg = EngineConfig {
        tp_size: 4,
        mtp_steps: 7,
        ..EngineConfig::default()
    };
    let mut model = ModelConfig::from_json_value(&json!({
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
            "shared_expert_intermediate_size": 512
        }
    }))
    .unwrap();
    model.has_dflash2 = true;

    let p = AccelerationRegistry::resolve(&cfg, &hw4, &model);
    assert_eq!(p.gemm.policy, GemmAccelPolicy::Fp8Qpn8);
    assert!(p.gemm.active);
    assert_eq!(p.moe.policy, MoeAccelPolicy::SkinnyFp8Qpn8Hcx);
    assert!(p.moe.active);
    assert_eq!(p.lm_head.policy, LmHeadAccelPolicy::FullVocabQpn);
    assert!(p.lm_head.active);
    assert!(p.lm_head.reason.contains("DFlash2 draft"));
    assert!(!p.lm_head.reason.contains("hot-vocab"));
    assert_eq!(p.lm_head_top1.policy, LmHeadTop1Policy::P2pLl1HopTop1x);
    assert_eq!(p.comm.policy, CommAccelPolicy::P2pLl1Rtt);
    assert_eq!(p.spec.policy, SpecAccelPolicy::DFlash2Parallel);
    assert!(p.spec.active);
    assert_eq!(p.spec_draft_steps, 7);
    assert!(p.spec.reason.contains("L0/L1-39 (40L)"));
    assert!(p.spec.reason.contains("dynamic K<=7"));
}

#[test]
fn resolves_deepseek_v41_mxfp4_pp4_tp4_acceleration() {
    let hw4 = full_mesh_v100s(4);
    let cfg = EngineConfig {
        tp_size: 4,
        pp_size: 4,
        mtp_steps: 5,
        ..EngineConfig::default()
    };
    let model = ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280,
        "hidden_size": 5120,
        "intermediate_size": 12288,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "head_dim": 192,
        "n_routed_experts": 384,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 1536,
        "shared_expert_intermediate_size": 1536
    }))
    .unwrap();

    let p = AccelerationRegistry::resolve(&cfg, &hw4, &model);
    assert_eq!(p.gemm.policy, GemmAccelPolicy::Fp8Qpn8);
    assert!(p.gemm.active);
    assert_eq!(p.moe.policy, MoeAccelPolicy::Mxfp4QpnOverlap);
    assert!(p.moe.active);
    assert_eq!(p.lm_head.policy, LmHeadAccelPolicy::Fp16Sharded);
    assert!(p.lm_head.active);
    assert_eq!(p.lm_head_top1.policy, LmHeadTop1Policy::P2pLl1HopTop1x);
    assert_eq!(p.comm.policy, CommAccelPolicy::P2pLl1Rtt);
    assert!(p.comm.reason.contains("PP4"));
    assert_eq!(p.spec.policy, SpecAccelPolicy::DSparkMarkov);
    assert!(p.spec.active);
    assert_eq!(p.spec_draft_steps, 5);
}

#[test]
fn resolves_llama_qwen_wna16_gguf_and_inkling2_with_fallbacks() {
    let hw1 = full_mesh_v100s(1);
    let hw4 = full_mesh_v100s(4);

    let wna16 = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
        "vocab_size": 151936,
        "hidden_size": 4096,
        "intermediate_size": 11008,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "full_attention_interval": 1,
        "attn_output_gate": false
    }))
    .unwrap();
    let cfg_tp1 = EngineConfig {
        tp_size: 1,
        mtp_steps: 4,
        ..EngineConfig::default()
    };
    let p_wna = AccelerationRegistry::resolve(&cfg_tp1, &hw1, &wna16);
    assert_eq!(p_wna.gemm.policy, GemmAccelPolicy::Wna16QpnHmma);
    assert!(p_wna.gemm.active);
    assert_eq!(p_wna.comm.policy, CommAccelPolicy::SingleGpu);
    assert!(!p_wna.comm.active);
    assert_eq!(p_wna.lm_head_top1.policy, LmHeadTop1Policy::DeviceArgmax);
    assert_eq!(p_wna.spec.policy, SpecAccelPolicy::NgramLookup);
    assert!(p_wna.spec.active);
    assert_eq!(p_wna.spec_draft_steps, 4);

    let gguf = ModelConfig::from_json_value(&json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "quantization_config": {"quant_method": "gguf", "ggml_type": "Q4_K_M", "avg_bits_per_weight": 4.8},
        "vocab_size": 128256,
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "full_attention_interval": 1,
        "attn_output_gate": false
    }))
    .unwrap();
    let cfg_no_spec = EngineConfig {
        tp_size: 4,
        mtp_steps: 0,
        ..EngineConfig::default()
    };
    let p_gguf = AccelerationRegistry::resolve(&cfg_no_spec, &hw4, &gguf);
    assert_eq!(p_gguf.gemm.policy, GemmAccelPolicy::GgufDp4a);
    assert!(p_gguf.gemm.active);
    assert_eq!(p_gguf.lm_head_top1.policy, LmHeadTop1Policy::P2pLl1HopTop1x);
    assert_eq!(p_gguf.spec.policy, SpecAccelPolicy::None);
    assert!(!p_gguf.spec.active);
    assert_eq!(p_gguf.spec_draft_steps, 0);

    let inkling = ModelConfig::from_json_value(&json!({
        "architectures": ["Inkling2ForCausalLM"],
        "model_type": "inkling2",
        "vocab_size": 65536,
        "hidden_size": 2048,
        "intermediate_size": 5632,
        "num_hidden_layers": 24,
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "tie_word_embeddings": true
    }))
    .unwrap();
    let p_ink = AccelerationRegistry::resolve(&cfg_tp1, &hw1, &inkling);
    assert_eq!(p_ink.gemm.policy, GemmAccelPolicy::Fp16M8);
    assert!(p_ink.gemm.active);
    assert_eq!(p_ink.comm.policy, CommAccelPolicy::SingleGpu);
    assert_eq!(p_ink.spec.policy, SpecAccelPolicy::NgramLookup);
    assert!(p_ink.spec.active);

    // Missing NVLink mesh on SM70 resolves cleanly to PcieHostMappedLl with explicit reason.
    let no_nvl = vec![make_v100(0, 0), make_v100(1, 0)];
    let cfg_tp2 = EngineConfig {
        tp_size: 2,
        strict_plan: false,
        ..EngineConfig::default()
    };
    let p_pcie = AccelerationRegistry::resolve(&cfg_tp2, &no_nvl, &inkling);
    assert_eq!(p_pcie.comm.policy, CommAccelPolicy::PcieHostMappedLl);
    assert!(p_pcie.comm.active);
    assert!(p_pcie.comm.reason.contains("NVLink"));

    // Non-SM70 GPU falls back cleanly to cuBLASLt + NCCL with explicit reasons.
    let mut sm80 = full_mesh_v100s(2);
    sm80[0].sm_major = 8;
    sm80[1].sm_major = 8;
    let p_sm80 = AccelerationRegistry::resolve(&cfg_tp2, &sm80, &wna16);
    assert_eq!(p_sm80.gemm.policy, GemmAccelPolicy::CuBlasLt);
    assert!(!p_sm80.gemm.active);
    assert_eq!(p_sm80.comm.policy, CommAccelPolicy::NcclRing);
    assert!(!p_sm80.comm.active);
}

struct TempPackDir(PathBuf);

impl TempPackDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "onecat_accel_spec_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn write_qwen4_pack(
        &self,
        num_layers: usize,
        config_mtp_layers: Option<usize>,
        pack_has_mtp: bool,
        pack_has_dflash2: bool,
    ) {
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
        if let Some(n) = config_mtp_layers {
            text["mtp_num_hidden_layers"] = json!(n);
        }
        let cfg = json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
            "text_config": text
        });
        fs::write(
            self.0.join("config.json"),
            serde_json::to_vec(&cfg).unwrap(),
        )
        .unwrap();
        fs::write(
            self.0.join("pack_meta.json"),
            serde_json::to_vec(&json!({
                "has_mtp": pack_has_mtp,
                "has_dflash2": pack_has_dflash2,
                "tp_size": 4
            }))
            .unwrap(),
        )
        .unwrap();
    }
}

impl Drop for TempPackDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn rsi_0054_native_mtp_only_40l_and_48l_flash_next_never_mislabel_dflash2_or_l39() {
    let hw4 = full_mesh_v100s(4);

    // 1. 40-layer Qwen4-35B-A3B-NVFP4 native MTP-4 fixed (exact RSI-0054 repro).
    let pack40 = TempPackDir::new("q4_40l_mtp");
    pack40.write_qwen4_pack(40, None, true, false);
    let cfg40 = EngineConfig {
        model_path: pack40.0.clone(),
        pack_dir: pack40.0.clone(),
        tp_size: 4,
        mtp_steps: 4,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model40 = ModelConfig::from_engine_config(&cfg40).unwrap();
    let plan40 = SM70ExecutionPlan::resolve(&cfg40, &hw4, &model40).unwrap();
    assert_eq!(plan40.accel.spec.policy, SpecAccelPolicy::MtpAutoregressive);
    assert!(plan40.accel.spec.active);
    assert_eq!(plan40.accel.spec.policy.method(), Some("mtp"));
    assert_eq!(plan40.mtp_steps, 4);
    assert_eq!(plan40.accel.spec_draft_steps, 4);
    assert!(!plan40.spec_dynamic);
    assert!(plan40.accel.spec.reason.contains("MTP-4"));
    assert!(plan40.accel.spec.reason.contains("fixed K=4"));
    assert!(plan40.accel.spec.reason.contains("40L"));
    assert!(!plan40.accel.spec.reason.contains("DFlash2"));
    assert!(!plan40.accel.spec.reason.contains("L1-39"));
    assert_eq!(plan40.accel.lm_head.policy, LmHeadAccelPolicy::FullVocabQpn);
    assert!(plan40.accel.lm_head.reason.contains("MTP draft"));
    assert!(!plan40.accel.lm_head.reason.contains("DFlash2"));
    assert!(!plan40.accel.lm_head.reason.contains("hot-vocab"));
    let manifest40 = plan40.manifest_string();
    assert!(manifest40.contains("Spec: mtp (k=4, fixed)"));
    assert!(!manifest40.contains("DFlash2"));
    let json40: serde_json::Value = serde_json::to_value(&plan40).unwrap();
    assert_eq!(json40["mtp_steps"], 4);
    assert_eq!(json40["spec_dynamic"], false);
    assert_eq!(json40["accel"]["spec"]["policy"], "mtp_autoregressive");

    // 2. 48-layer Flash-Next native MTP-5: both fixed and dynamic K, plus K=7 capped to 5.
    let pack48 = TempPackDir::new("flash_next_48l_mtp");
    pack48.write_qwen4_pack(48, Some(1), true, false);
    let mut cfg48 = EngineConfig {
        model_path: pack48.0.clone(),
        pack_dir: pack48.0.clone(),
        tp_size: 4,
        mtp_steps: 5,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model48 = ModelConfig::from_engine_config(&cfg48).unwrap();
    let plan48_fixed = SM70ExecutionPlan::resolve(&cfg48, &hw4, &model48).unwrap();
    assert_eq!(
        plan48_fixed.accel.spec.policy,
        SpecAccelPolicy::MtpAutoregressive
    );
    assert_eq!(plan48_fixed.mtp_steps, 5);
    assert!(!plan48_fixed.spec_dynamic);
    assert!(plan48_fixed.accel.spec.reason.contains("MTP-5"));
    assert!(plan48_fixed.accel.spec.reason.contains("fixed K=5"));
    assert!(plan48_fixed.accel.spec.reason.contains("48L"));
    assert!(!plan48_fixed.accel.spec.reason.contains("L1-39"));
    assert!(!plan48_fixed.accel.spec.reason.contains("DFlash2"));
    assert!(
        plan48_fixed
            .manifest_string()
            .contains("Spec: mtp (k=5, fixed)")
    );

    cfg48.spec_dynamic = true;
    let plan48_dyn = SM70ExecutionPlan::resolve(&cfg48, &hw4, &model48).unwrap();
    assert!(plan48_dyn.spec_dynamic);
    assert!(plan48_dyn.accel.spec.reason.contains("dynamic K<=5"));
    assert!(plan48_dyn.accel.spec.reason.contains("48L"));
    assert!(
        plan48_dyn
            .manifest_string()
            .contains("Spec: mtp (k=5, dynamic)")
    );

    // Standalone Qwen4/Flash-Next MTP caps runtime steps at 5 even when caller passes 7.
    cfg48.mtp_steps = 7;
    let plan48_cap = SM70ExecutionPlan::resolve(&cfg48, &hw4, &model48).unwrap();
    assert_eq!(plan48_cap.mtp_steps, 5);
    assert_eq!(plan48_cap.accel.spec_draft_steps, 5);
    assert!(plan48_cap.accel.spec.reason.contains("MTP-5"));
}

#[test]
fn rsi_0054_dflash2_only_and_both_present_prefer_dflash2_with_exact_layer_range() {
    let hw4 = full_mesh_v100s(4);

    // 1. DFlash2-only on 48-layer Flash-Next derives L0/L1-47 (never hardcoded L1-39).
    let pack_df = TempPackDir::new("flash_next_48l_df");
    pack_df.write_qwen4_pack(48, Some(1), false, true);
    let cfg_df = EngineConfig {
        model_path: pack_df.0.clone(),
        pack_dir: pack_df.0.clone(),
        tp_size: 4,
        mtp_steps: 7,
        spec_dynamic: false,
        ..EngineConfig::default()
    };
    let model_df = ModelConfig::from_engine_config(&cfg_df).unwrap();
    let plan_df = SM70ExecutionPlan::resolve(&cfg_df, &hw4, &model_df).unwrap();
    assert_eq!(plan_df.accel.spec.policy, SpecAccelPolicy::DFlash2Parallel);
    assert!(plan_df.accel.spec.active);
    assert_eq!(plan_df.mtp_steps, 7);
    assert!(!plan_df.spec_dynamic);
    assert!(plan_df.accel.spec.reason.contains("DFlash2-7"));
    assert!(plan_df.accel.spec.reason.contains("fixed K=7"));
    assert!(plan_df.accel.spec.reason.contains("L0/L1-47 (48L)"));
    assert!(!plan_df.accel.spec.reason.contains("L1-39"));
    assert!(plan_df.accel.lm_head.reason.contains("DFlash2 draft"));
    assert!(
        plan_df
            .manifest_string()
            .contains("Spec: dflash2 (k=7, fixed)")
    );

    // 2. Both MTP and DFlash2 present: matches runtime precedence (DFlash2 wins over MTP).
    let pack_both = TempPackDir::new("flash_next_48l_both");
    pack_both.write_qwen4_pack(48, Some(1), true, true);
    let cfg_both = EngineConfig {
        model_path: pack_both.0.clone(),
        pack_dir: pack_both.0.clone(),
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
    assert!(plan_both.accel.spec.active);
    assert_eq!(plan_both.mtp_steps, 7);
    assert!(plan_both.spec_dynamic);
    assert!(plan_both.accel.spec.reason.contains("dynamic K<=7"));
    assert!(plan_both.accel.spec.reason.contains("L0/L1-47 (48L)"));
    assert!(plan_both.accel.lm_head.reason.contains("DFlash2 draft"));
    // Both-present budgets the same 5-layer DFlash2 KV block size as DFlash2-only.
    assert_eq!(plan_both.vram.kv_block_bytes, plan_df.vram.kv_block_bytes);

    // 3. Qwen3.5 Dense A3 switches cleanly between MTP draft and DFlash2 draft.
    let mut q35 = ModelConfig::from_json_value(&json!({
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
    let cfg35 = EngineConfig {
        tp_size: 4,
        mtp_steps: 4,
        ..EngineConfig::default()
    };
    let p_mtp = AccelerationRegistry::resolve(&cfg35, &hw4, &q35);
    assert_eq!(p_mtp.spec.policy, SpecAccelPolicy::MtpAutoregressive);
    assert!(p_mtp.lm_head.reason.contains("MTP draft"));
    assert!(!p_mtp.lm_head.reason.contains("DFlash2"));
    q35.has_dflash2 = true;
    let p_df = AccelerationRegistry::resolve(&cfg35, &hw4, &q35);
    assert_eq!(p_df.spec.policy, SpecAccelPolicy::DFlash2Parallel);
    assert!(p_df.lm_head.reason.contains("DFlash2 draft"));
    assert!(!p_df.lm_head.reason.contains("MTP draft"));
}

#[test]
fn rsi_0054_no_drafter_and_disabled_spec_hide_speculative_and_dynamic_flags() {
    let hw4 = full_mesh_v100s(4);

    // 1. Qwen4 pack with neither DFlash2 nor MTP (even if config.json mentions mtp_num_hidden_layers).
    let pack_none = TempPackDir::new("q4_no_drafter");
    pack_none.write_qwen4_pack(40, Some(1), false, false);
    let cfg_none = EngineConfig {
        model_path: pack_none.0.clone(),
        pack_dir: pack_none.0.clone(),
        tp_size: 4,
        mtp_steps: 4,
        spec_dynamic: true,
        ..EngineConfig::default()
    };
    let model_none = ModelConfig::from_engine_config(&cfg_none).unwrap();
    let plan_none = SM70ExecutionPlan::resolve(&cfg_none, &hw4, &model_none).unwrap();
    assert_eq!(plan_none.accel.spec.policy, SpecAccelPolicy::None);
    assert!(!plan_none.accel.spec.active);
    assert_eq!(plan_none.accel.spec.policy.method(), None);
    assert_eq!(plan_none.mtp_steps, 0);
    assert_eq!(plan_none.accel.spec_draft_steps, 0);
    assert!(!plan_none.spec_dynamic);
    assert_eq!(
        plan_none.accel.lm_head.policy,
        LmHeadAccelPolicy::Fp16Sharded
    );
    assert!(!plan_none.accel.lm_head.reason.contains("DFlash2"));
    assert!(!plan_none.accel.lm_head.reason.contains("MTP"));
    assert!(plan_none.manifest_string().contains("Spec: off"));

    // 2. Explicit --mtp-steps 0 disables speculative even when native MTP is packed.
    let pack_mtp = TempPackDir::new("q4_mtp_off");
    pack_mtp.write_qwen4_pack(48, Some(1), true, false);
    let cfg_off = EngineConfig {
        model_path: pack_mtp.0.clone(),
        pack_dir: pack_mtp.0.clone(),
        tp_size: 4,
        mtp_steps: 0,
        spec_dynamic: true,
        ..EngineConfig::default()
    };
    let model_mtp = ModelConfig::from_engine_config(&cfg_off).unwrap();
    let plan_off = SM70ExecutionPlan::resolve(&cfg_off, &hw4, &model_mtp).unwrap();
    assert_eq!(plan_off.accel.spec.policy, SpecAccelPolicy::None);
    assert!(!plan_off.accel.spec.active);
    assert_eq!(plan_off.mtp_steps, 0);
    assert_eq!(plan_off.accel.spec_draft_steps, 0);
    assert!(!plan_off.spec_dynamic);
    assert!(!plan_off.accel.lm_head.reason.contains("DFlash2"));
    assert!(!plan_off.accel.lm_head.reason.contains("MTP"));
    assert!(plan_off.manifest_string().contains("Spec: off"));

    // 3. K=1 forces fixed mode (matching scheduler dynamic_spec_enabled() requiring k > 1).
    let cfg_k1 = EngineConfig {
        mtp_steps: 1,
        spec_dynamic: true,
        ..cfg_off
    };
    let plan_k1 = SM70ExecutionPlan::resolve(&cfg_k1, &hw4, &model_mtp).unwrap();
    assert_eq!(
        plan_k1.accel.spec.policy,
        SpecAccelPolicy::MtpAutoregressive
    );
    assert_eq!(plan_k1.mtp_steps, 1);
    assert!(!plan_k1.spec_dynamic);
    assert!(plan_k1.accel.spec.reason.contains("fixed K=1"));

    // 4. Hybrid Qwen3.5 Dense without MTP or DFlash2 reports None (never phantom NgramLookup).
    let q35_no_mtp = ModelConfig::from_json_value(&json!({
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
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "mtp_num_hidden_layers": 0
        }
    }))
    .unwrap();
    let cfg_q35 = EngineConfig {
        tp_size: 4,
        mtp_steps: 4,
        spec_dynamic: true,
        ..EngineConfig::default()
    };
    let plan_q35_none = SM70ExecutionPlan::resolve(&cfg_q35, &hw4, &q35_no_mtp).unwrap();
    assert_eq!(plan_q35_none.accel.spec.policy, SpecAccelPolicy::None);
    assert!(!plan_q35_none.accel.spec.active);
    assert_eq!(plan_q35_none.mtp_steps, 0);
    assert!(!plan_q35_none.spec_dynamic);
}

#[test]
fn rsi0075_flash_next_nvfp4_moe_discloses_active_path_and_preserves_fallbacks() {
    let hw4 = full_mesh_v100s(4);
    let hw2 = full_mesh_v100s(2);
    let flash_next_nvfp4 = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2560,
            "intermediate_size": 4096,
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512
        }
    }))
    .unwrap();

    // 1. TP4 NVLink SM70 -> SkinnyNvfp4Qpn2Hcx active; [6] MoE and [A2] MoE never contradict.
    let cfg_tp4 = EngineConfig {
        tp_size: 4,
        ..EngineConfig::default()
    };
    let plan_tp4 = SM70ExecutionPlan::resolve(&cfg_tp4, &hw4, &flash_next_nvfp4).unwrap();
    assert_eq!(plan_tp4.kernels.moe, "sm70_moe_fused_nvfp4");
    assert_eq!(
        plan_tp4.accel.moe.policy,
        MoeAccelPolicy::SkinnyNvfp4Qpn2Hcx
    );
    assert!(plan_tp4.accel.moe.active);
    assert!(plan_tp4.accel.moe.reason.contains("512E top-10"));
    assert!(plan_tp4.accel.moe.reason.contains("grouped NVFP4 prefill"));
    assert!(!plan_tp4.accel.moe.reason.contains("FP16 MoE fallback"));
    let manifest = plan_tp4.manifest_string();
    assert!(manifest.contains("[6] MoE        : sm70_moe_fused_nvfp4"));
    assert!(manifest.contains("[A2] MoE       : skinny_nvfp4_qpn2_hcx"));
    assert!(manifest.contains("[ACTIVE  ] (SM70 TP4 NVLink skinny NVFP4"));
    assert!(!manifest.contains("standard FP16 MoE fallback for quant=nvfp4_group16"));

    // 2. TP2 SM70 NVFP4 MoE -> FusedNvfp4 active (HCX requires TP4 NVLink Qwen4).
    let cfg_tp2 = EngineConfig {
        tp_size: 2,
        ..EngineConfig::default()
    };
    let p_tp2 = AccelerationRegistry::resolve(&cfg_tp2, &hw2, &flash_next_nvfp4);
    assert_eq!(p_tp2.moe.policy, MoeAccelPolicy::FusedNvfp4);
    assert!(p_tp2.moe.active);
    assert!(p_tp2.moe.reason.contains("HCX requires TP4 NVLink"));

    // 3. True FP16 MoE preserves explicit standard FP16 fallback reason.
    let mut fp16_moe = flash_next_nvfp4.clone();
    fp16_moe.quant_scheme = QuantScheme::Fp16;
    let p_fp16 = AccelerationRegistry::resolve(&cfg_tp4, &hw4, &fp16_moe);
    assert_eq!(p_fp16.moe.policy, MoeAccelPolicy::None);
    assert!(!p_fp16.moe.active);
    assert!(
        p_fp16
            .moe
            .reason
            .contains("standard FP16 MoE fallback for quant=fp16")
    );

    // 4. Non-SM70 GPU preserves explicit non-SM70 fallback reason.
    let mut sm80 = full_mesh_v100s(4);
    for d in &mut sm80 {
        d.sm_major = 8;
    }
    let p_sm80 = AccelerationRegistry::resolve(&cfg_tp4, &sm80, &flash_next_nvfp4);
    assert_eq!(p_sm80.moe.policy, MoeAccelPolicy::None);
    assert!(!p_sm80.moe.active);
    assert!(p_sm80.moe.reason.contains("non-SM70 GPU"));
}

#[test]
fn pcie_switch_p2p_tier_resolves_pairwise_comm_and_p2p_ll_top1() {
    let hw_pcie_p2p: Vec<DeviceInfo> = (0..4)
        .map(|id| DeviceInfo {
            nvlink_peers_mask: 0,
            p2p_peers_mask: 0xF & !(1u32 << id),
            peer_atomic_mask: 0,
            can_map_host_memory: true,
            ..make_v100(id, 0)
        })
        .collect();
    let cfg = EngineConfig {
        tp_size: 4,
        ..EngineConfig::default()
    };
    let mcfg = ModelConfig::from_json_value(&serde_json::json!({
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
    .unwrap();
    let plan = crate::SM70ExecutionPlan::resolve(&cfg, &hw_pcie_p2p, &mcfg).unwrap();
    assert!(!plan.nvlink_full_mesh);
    assert_eq!(
        plan.interconnect.tier,
        crate::InterconnectTier::PcieSwitchP2p
    );
    assert_eq!(
        plan.interconnect.effective_mode,
        crate::CommBackendMode::PcieP2p
    );
    assert_eq!(plan.accel.comm.policy, CommAccelPolicy::PcieSwitchP2p);
    assert!(plan.accel.comm.active);
    assert_eq!(
        plan.accel.lm_head_top1.policy,
        LmHeadTop1Policy::P2pLl1HopTop1x
    );
    assert!(plan.prefill_lane.enabled);
}
