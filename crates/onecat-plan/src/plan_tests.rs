// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Comprehensive unit tests for `ModelConfig` parsing across all 5 model families
// and deterministic `SM70ExecutionPlan::resolve` (TP1/TP2/TP4/PP4, KV codecs, VRAM, strict guardrails).

use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_ops::DeviceInfo;
use serde_json::json;

use super::*;
use crate::model_config::LayerKind;

const GIB: u64 = 1024 * 1024 * 1024;

fn make_v100(id: i32, nvlink_mask: u32, sm_clock_mhz: i32, ecc: u64) -> DeviceInfo {
    DeviceInfo {
        device_id: id,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 * GIB,
        free_vram_bytes: 31 * GIB,
        nvlink_peers_mask: nvlink_mask,
        p2p_peers_mask: nvlink_mask,
        peer_atomic_mask: nvlink_mask,
        can_map_host_memory: true,
        ecc_uncorrected: ecc,
        name: "Tesla V100-SXM2-32GB".to_string(),
    }
}

fn full_mesh_v100s(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    (0..n as i32)
        .map(|id| make_v100(id, all_bits & !(1u32 << id), 1530, 0))
        .collect()
}

fn qwen35_dense_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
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
            "mtp_num_hidden_layers": 1,
            "eos_token_id": [248046, 248044]
        }
    }))
    .unwrap()
}

fn qwen4_moe_cfg() -> ModelConfig {
    let mut cfg = ModelConfig::from_json_value(&json!({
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
    }))
    .unwrap();
    cfg.has_dflash2 = true;
    cfg
}

fn deepseek_v41_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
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
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536,
        "shared_expert_intermediate_size": 1536
    }))
    .unwrap()
}

fn inkling2_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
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
    .unwrap()
}

fn llama_qwen3_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": 151936,
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "full_attention_interval": 1,
        "attn_output_gate": false,
        "partial_rotary_factor": 1.0,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": true,
        "bos_token_id": 151643,
        "eos_token_id": 151645
    }))
    .unwrap()
}

#[test]
fn parses_all_five_model_families_and_generation_config_eos() {
    let q35 = qwen35_dense_cfg();
    assert_eq!(q35.family, ModelFamily::Qwen35Dense);
    assert_eq!(q35.quant_scheme, QuantScheme::Nvfp4);
    assert_eq!(q35.num_gdn_layers(), 48);
    assert_eq!(q35.num_full_attention_layers(), 16);
    assert_eq!(q35.rotary_dim, 64);
    assert!(q35.attn_output_gate);
    assert!(q35.gemma_rms_norm);
    assert_eq!(q35.gdn_qkv_dim(), 2 * 16 * 128 + 48 * 128);
    assert_eq!(q35.mtp_num_hidden_layers, 1);

    let q4 = qwen4_moe_cfg();
    assert_eq!(q4.family, ModelFamily::Qwen4Moe);
    assert_eq!(q4.quant_scheme, QuantScheme::Fp8Block);
    assert_eq!(q4.num_gdn_layers(), 30);
    assert_eq!(q4.num_full_attention_layers(), 10);
    assert_eq!(q4.layer_types[3], LayerKind::QsaAttention);
    assert_eq!(q4.num_experts, 256);

    let dsv = deepseek_v41_cfg();
    assert_eq!(dsv.family, ModelFamily::DeepseekV41);
    assert_eq!(dsv.quant_scheme, QuantScheme::Mxfp4);
    assert_eq!(dsv.num_gdn_layers(), 0);
    assert_eq!(dsv.num_full_attention_layers(), 40);
    assert_eq!(dsv.layer_types[0], LayerKind::MlaAttention);
    assert_eq!(dsv.num_experts, 384);

    let ink = inkling2_cfg();
    assert_eq!(ink.family, ModelFamily::Inkling2);
    assert_eq!(ink.quant_scheme, QuantScheme::Fp16);
    assert!(!ink.gemma_rms_norm);
    assert!(!ink.attn_output_gate);
    assert_eq!(ink.rotary_dim, 128);

    let q3 = llama_qwen3_cfg();
    assert_eq!(q3.family, ModelFamily::Qwen35Dense);
    assert_eq!(q3.num_gdn_layers(), 0);
    assert_eq!(q3.num_full_attention_layers(), 36);
    assert_eq!(q3.rotary_dim, 128);
    assert_eq!(q3.bos_token_id, Some(151643));

    // Standard Qwen2 / Qwen2.5-VL without `layer_types` MUST route to pure FullAttention (LlamaQwenRank)
    // with standard RMSNorm (`gemma_rms_norm=false`), `partial_rotary_factor=1.0`, and `attn_output_gate=false`!
    let q25 = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": 152064,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4
    }))
    .unwrap();
    assert_eq!(q25.family, ModelFamily::Qwen35Dense);
    assert_eq!(q25.num_gdn_layers(), 0);
    assert_eq!(q25.num_full_attention_layers(), 28);
    assert!(!q25.gemma_rms_norm);
    assert!(!q25.attn_output_gate);
    assert_eq!(q25.rotary_dim, 128);

    // Gemma 4 routes cleanly to ModelFamily::Gemma4 with standard RMSNorm & sliding_attention acceptance.
    let g4 = ModelConfig::from_json_value(&json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "vocab_size": 262144,
            "hidden_size": 2816,
            "intermediate_size": 2112,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"]
        }
    }))
    .unwrap();
    assert_eq!(g4.family, ModelFamily::Gemma4);
    assert!(!g4.gemma_rms_norm);
    assert_eq!(g4.num_gdn_layers(), 0);
    assert_eq!(g4.num_full_attention_layers(), 4);
    assert_eq!(g4.num_experts, 128);

    // Compressed-tensors FP8 (`float-quantized`, num_bits=8, type="float") resolves to Fp8Block.
    let ct_fp8 = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "num_hidden_layers": 4,
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {
                "group_0": {
                    "format": "float-quantized",
                    "weights": { "num_bits": 8, "type": "float" }
                }
            }
        }
    }))
    .unwrap();
    assert_eq!(ct_fp8.quant_scheme, QuantScheme::Fp8Block);

    // Invalid layer_types length and unknown variant rejected.
    assert!(
        ModelConfig::from_json_value(&json!({
            "num_hidden_layers": 2,
            "layer_types": ["full_attention"]
        }))
        .is_err()
    );
    assert!(
        ModelConfig::from_json_value(&json!({
            "num_hidden_layers": 1,
            "layer_types": ["bogus_layer"]
        }))
        .is_err()
    );

    // from_model_dir merges generation_config.json EOS IDs.
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp = std::env::temp_dir().join(format!(
        "onecat_plan_cfg_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    fs::write(
        tmp.join("config.json"),
        serde_json::to_vec(&json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 4,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "full_attention_interval": 1,
            "eos_token_id": 2
        }))
        .unwrap(),
    )
    .unwrap();
    fs::write(
        tmp.join("generation_config.json"),
        serde_json::to_vec(&json!({"eos_token_id": [2, 128009]})).unwrap(),
    )
    .unwrap();
    let from_dir = ModelConfig::from_model_dir(&tmp).unwrap();
    assert_eq!(from_dir.eos_token_ids, vec![2, 128009]);
    let _ = fs::remove_dir_all(tmp);
}

#[test]
fn packed_dflash_preserves_verify_acceleration_and_reports_the_selected_drafter() {
    let mut model = qwen35_dense_cfg();
    let cfg = EngineConfig {
        tp_size: 4,
        mtp_steps: 4,
        ..Default::default()
    };
    let hw = full_mesh_v100s(4);
    let native = SM70ExecutionPlan::resolve(&cfg, &hw, &model).unwrap();
    model.has_dflash2 = true;
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw, &model).unwrap();
    assert_eq!(plan.accel.spec.policy.method(), Some("dflash2"));
    assert_eq!(plan.accel.spec_draft_steps, 4);
    assert_eq!(plan.accel.lm_head.policy, native.accel.lm_head.policy);
    assert!(plan.spec_dynamic);
    let q4 = SM70ExecutionPlan::resolve(&cfg, &hw, &qwen4_moe_cfg()).unwrap();
    assert!(q4.spec_dynamic);
}

#[test]
fn resolves_tp1_tp2_tp4_pp4_and_kv_codec_vram_scaling() {
    let hw4 = full_mesh_v100s(4);

    // TP1 Inkling2 FP16
    let cfg1 = EngineConfig {
        tp_size: 1,
        max_concurrency: 16,
        ..EngineConfig::default()
    };
    let p_tp1 = SM70ExecutionPlan::resolve(&cfg1, &hw4, &inkling2_cfg()).unwrap();
    assert_eq!(p_tp1.kernels.comm, "single_gpu_noop");
    assert_eq!(p_tp1.kernels.gemm, "cublas_fp16_fp32acc");
    assert_eq!(p_tp1.mtp_steps, 0);
    assert!(p_tp1.manifest_string().contains("[10] Graphs"));

    // TP2 Qwen3.5 Dense NVFP4 — compare FP16 vs INT8 vs NVFP4 KV cache capacities
    let q35 = qwen35_dense_cfg();
    let mut cfg2 = EngineConfig {
        tp_size: 2,
        kv_codec: KvCodecKind::Fp16,
        ..EngineConfig::default()
    };
    let p_fp16 = SM70ExecutionPlan::resolve(&cfg2, &hw4, &q35).unwrap();
    cfg2.kv_codec = KvCodecKind::Int8PerTokenHead;
    let p_int8 = SM70ExecutionPlan::resolve(&cfg2, &hw4, &q35).unwrap();
    cfg2.kv_codec = KvCodecKind::Nvfp4Planar;
    let p_fp4 = SM70ExecutionPlan::resolve(&cfg2, &hw4, &q35).unwrap();
    assert_eq!(p_fp16.kernels.comm, "nvlink_p2p_fused_ar_rmsnorm");
    assert_eq!(
        p_fp16.kernels.gemm,
        "sm70_nvfp4_qpn2_decode + cublaslt_fp16_prefill"
    );
    assert!(p_int8.vram.kv_block_bytes < p_fp16.vram.kv_block_bytes);
    assert!(p_fp4.vram.kv_block_bytes < p_int8.vram.kv_block_bytes);
    assert!(p_int8.vram.num_kv_blocks > p_fp16.vram.num_kv_blocks);
    assert!(p_fp4.vram.num_kv_blocks > p_int8.vram.num_kv_blocks);

    // TP4 Qwen4-MoE (num_kv_heads=2 < tp=4 KV replication!)
    let cfg4 = EngineConfig {
        tp_size: 4,
        ..EngineConfig::default()
    };
    let p_q4 = SM70ExecutionPlan::resolve(&cfg4, &hw4, &qwen4_moe_cfg()).unwrap();
    assert_eq!(
        p_q4.kernels.attention,
        "flash_v100_paged_sm70 + qsa_4warp_zerospill"
    );
    assert_eq!(p_q4.kernels.moe, "sm70_moe_fused_fp8_block");
    assert_eq!(p_q4.mtp_steps, 4);

    // TP4 x PP4 DeepSeek-V4.1 MXFP4 (INT8 Group-64 KV + DCP=4 + Window Ring + Layer-20 Pruning)
    let cfg_pp4 = EngineConfig {
        tp_size: 4,
        pp_size: 4,
        mtp_steps: 5,
        ..EngineConfig::default()
    };
    let p_v41 = SM70ExecutionPlan::resolve(&cfg_pp4, &hw4, &deepseek_v41_cfg()).unwrap();
    assert_eq!(p_v41.tp_size, 4);
    assert_eq!(p_v41.pp_size, 4);
    assert_eq!(p_v41.dcp_size, 4);
    assert_eq!(p_v41.kernels.attention, "flash_v100_mla_dcp_int8_sm70");
    assert_eq!(p_v41.kernels.moe, "sm70_moe_fused_mxfp4");
    assert_eq!(p_v41.mtp_steps, 5);
    assert!(p_v41.vram.num_kv_blocks >= 16);
}

#[test]
fn strict_plan_enforces_sm70_clock_ecc_nvlink_and_config_guardrails() {
    let model = inkling2_cfg();
    let mut cfg = EngineConfig {
        tp_size: 2,
        strict_plan: true,
        min_sm_clock_mhz: 1400,
        ..EngineConfig::default()
    };

    // 1. Non-SM70 GPU rejected under strict_plan=true, allowed when false.
    let mut non_sm70 = full_mesh_v100s(2);
    non_sm70[1].sm_major = 8;
    non_sm70[1].sm_minor = 0;
    assert!(SM70ExecutionPlan::resolve(&cfg, &non_sm70, &model).is_err());
    cfg.strict_plan = false;
    assert!(SM70ExecutionPlan::resolve(&cfg, &non_sm70, &model).is_ok());

    // 2. Low SM clock rejected under strict_plan=true.
    cfg.strict_plan = true;
    let mut slow_clk = full_mesh_v100s(2);
    slow_clk[0].sm_clock_mhz = 1100;
    assert!(SM70ExecutionPlan::resolve(&cfg, &slow_clk, &model).is_err());

    // 3. Uncorrected ECC error rejected under strict_plan=true.
    let mut bad_ecc = full_mesh_v100s(2);
    bad_ecc[1].ecc_uncorrected = 1;
    assert!(SM70ExecutionPlan::resolve(&cfg, &bad_ecc, &model).is_err());

    // 4. Missing NVLink mesh on SM70 succeeds under strict_plan=true via host-mapped PCIe LL comm.
    let no_nvl = vec![make_v100(0, 0, 1530, 0), make_v100(1, 0, 1530, 0)];
    let p_pcie = SM70ExecutionPlan::resolve(&cfg, &no_nvl, &model).unwrap();
    assert!(!p_pcie.nvlink_full_mesh);
    assert_eq!(p_pcie.kernels.comm, "pcie_host_mapped_ll_sm70");

    // 5. Invalid config parameters & VRAM exhaustion rejected.
    let hw4 = full_mesh_v100s(4);
    cfg.strict_plan = true;
    cfg.tp_size = 3;
    assert!(SM70ExecutionPlan::resolve(&cfg, &hw4, &model).is_err());
    cfg.tp_size = 2;
    cfg.block_size = 12;
    assert!(SM70ExecutionPlan::resolve(&cfg, &hw4, &model).is_err());
    cfg.block_size = 16;
    cfg.mtp_steps = 8;
    assert!(SM70ExecutionPlan::resolve(&cfg, &hw4, &model).is_err());
    cfg.mtp_steps = 0;
    let mut tiny_vram = full_mesh_v100s(2);
    tiny_vram[0].total_vram_bytes = 512 * 1024 * 1024;
    assert!(SM70ExecutionPlan::resolve(&cfg, &tiny_vram, &model).is_err());
}

#[test]
fn detects_wna16_and_gguf_quant_schemes_and_scales_vram_budgets() {
    let make_dense = |qc: serde_json::Value| -> ModelConfig {
        let mut root = json!({
            "architectures": ["Qwen2ForCausalLM"],
            "model_type": "qwen2",
            "vocab_size": 151936,
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "full_attention_interval": 1,
            "attn_output_gate": false
        });
        if !qc.is_null() {
            root["quantization_config"] = qc;
        }
        ModelConfig::from_json_value(&root).unwrap()
    };

    let fp16 = make_dense(serde_json::Value::Null);
    let awq = make_dense(
        json!({"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": true}),
    );
    let gptq4 =
        make_dense(json!({"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true}));
    let gptq8 =
        make_dense(json!({"quant_method": "gptq", "bits": 8, "group_size": 128, "sym": true}));
    let ct_w4 = make_dense(json!({
        "quant_method": "compressed-tensors",
        "config_groups": {"group_0": {"weights": {"type": "int", "num_bits": 4, "group_size": 128}}}
    }));
    let ct_w8 = make_dense(json!({
        "quant_method": "compressed-tensors",
        "config_groups": {"group_0": {"weights": {"type": "int", "num_bits": 8, "group_size": 128}}}
    }));
    let gguf_iq3s = make_dense(
        json!({"quant_method": "gguf", "ggml_type": "IQ3_S", "avg_bits_per_weight": 3.4375}),
    );

    assert_eq!(fp16.quant_scheme, QuantScheme::Fp16);
    assert_eq!(awq.quant_scheme, QuantScheme::Awq);
    assert_eq!(gptq4.quant_scheme, QuantScheme::Gptq);
    assert_eq!(gptq8.quant_scheme, QuantScheme::W8A16);
    assert_eq!(ct_w4.quant_scheme, QuantScheme::W4A16);
    assert_eq!(ct_w8.quant_scheme, QuantScheme::W8A16);
    assert_eq!(gguf_iq3s.quant_scheme, QuantScheme::GgufNative);
    assert!((gguf_iq3s.quant_bits_per_weight - 3.4375).abs() < 1e-4);

    let hw = full_mesh_v100s(1);
    let cfg = EngineConfig {
        tp_size: 1,
        ..EngineConfig::default()
    };
    let p_fp16 = SM70ExecutionPlan::resolve(&cfg, &hw, &fp16).unwrap();
    let p_w8 = SM70ExecutionPlan::resolve(&cfg, &hw, &gptq8).unwrap();
    let p_awq = SM70ExecutionPlan::resolve(&cfg, &hw, &awq).unwrap();
    let p_iq3s = SM70ExecutionPlan::resolve(&cfg, &hw, &gguf_iq3s).unwrap();

    assert_eq!(
        p_awq.kernels.gemm,
        "sm70_wna16_u4_qpn_decode + cublaslt_fp16_prefill"
    );
    assert_eq!(
        p_w8.kernels.gemm,
        "sm70_wna16_u8_qpn_decode + cublaslt_fp16_prefill"
    );
    assert_eq!(
        p_iq3s.kernels.gemm,
        "sm70_gguf_dp4a_decode + cublaslt_fp16_prefill"
    );
    assert!(p_iq3s.vram.estimated_weights_bytes < p_awq.vram.estimated_weights_bytes);
    assert!(p_awq.vram.estimated_weights_bytes < p_w8.vram.estimated_weights_bytes);
    assert!(p_w8.vram.estimated_weights_bytes < p_fp16.vram.estimated_weights_bytes);
    assert!(p_iq3s.vram.num_kv_blocks > p_awq.vram.num_kv_blocks);
    assert!(p_awq.vram.num_kv_blocks > p_w8.vram.num_kv_blocks);
    assert!(p_w8.vram.num_kv_blocks > p_fp16.vram.num_kv_blocks);
    assert!(p_iq3s.manifest_string().contains("quant=gguf_native"));
    assert!(p_awq.manifest_string().contains("quant=awq_w4a16"));
}

#[test]
fn qwen4_fp8_int8_and_default_dcp_scale_budgeted_kv_blocks() {
    let hw = full_mesh_v100s(4);
    let q4 = qwen4_moe_cfg();

    let mut cfg = EngineConfig {
        tp_size: 4,
        ..EngineConfig::default()
    };
    // Default DCP=2 for Qwen4-MoE (2 KV heads on TP=4) on both 4x32GB and 4x16GB V100:
    // +61% KV/prefix-cache capacity (>1.48M tokens at C=32) + 0.5x KV HBM reads!
    let p_fp16_dcp = SM70ExecutionPlan::resolve(&cfg, &hw, &q4).unwrap();
    assert_eq!(p_fp16_dcp.dcp_size, 2);
    assert_eq!(p_fp16_dcp.dcp_rank(0), 0);
    assert_eq!(p_fp16_dcp.dcp_rank(1), 1);
    assert_eq!(p_fp16_dcp.dcp_rank(2), 0);
    assert_eq!(p_fp16_dcp.dcp_rank(3), 1);
    assert!(p_fp16_dcp.manifest_string().contains("DCP=2"));
    assert_eq!(p_fp16_dcp.vram.kv_block_bytes, 133_120);

    cfg.kv_codec = KvCodecKind::Fp8E4m3;
    let p_fp8_dcp = SM70ExecutionPlan::resolve(&cfg, &hw, &q4).unwrap();
    cfg.kv_codec = KvCodecKind::Int8PerTokenHead;
    let p_int8_dcp = SM70ExecutionPlan::resolve(&cfg, &hw, &q4).unwrap();
    assert_eq!(p_fp8_dcp.vram.kv_block_bytes, 72_960);
    assert_eq!(p_int8_dcp.vram.kv_block_bytes, 72_960);
    assert_eq!(p_fp8_dcp.kv_codec, KvCodecKind::Fp8E4m3);
    assert_eq!(p_fp8_dcp.kernels.kv_codec, "fp8_e4m3");
    assert_eq!(p_int8_dcp.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(p_int8_dcp.kernels.kv_codec, "int8_per_token_head");
    let ratio = p_fp8_dcp.vram.num_kv_blocks as f64 / p_fp16_dcp.vram.num_kv_blocks as f64;
    assert!(ratio > 1.80 && ratio < 2.0, "got {ratio:.3}x");
    assert_eq!(p_int8_dcp.vram.num_kv_blocks, p_fp8_dcp.vram.num_kv_blocks);
    assert_eq!(
        p_int8_dcp.vram.kv_capacity_tokens,
        p_fp8_dcp.vram.kv_capacity_tokens
    );

    // Explicit DCP disable matches exact unsharded block sizes (215_040 / 114_560)
    cfg.kv_codec = KvCodecKind::Fp16;
    let p_fp16_nodcp = SM70ExecutionPlan::resolve_with_dcp(&cfg, &hw, &q4, false).unwrap();
    assert_eq!(p_fp16_nodcp.dcp_size, 1);
    assert!(!p_fp16_nodcp.manifest_string().contains("DCP="));
    assert_eq!(p_fp16_nodcp.vram.kv_block_bytes, 215_040);
    assert!(p_fp16_dcp.vram.num_kv_blocks > p_fp16_nodcp.vram.num_kv_blocks * 15 / 10);

    cfg.kv_codec = KvCodecKind::Fp8E4m3;
    let p_fp8_nodcp = SM70ExecutionPlan::resolve_with_dcp(&cfg, &hw, &q4, false).unwrap();
    assert_eq!(p_fp8_nodcp.vram.kv_block_bytes, 114_560);

    cfg.kv_codec = KvCodecKind::Nvfp4Planar;
    assert!(SM70ExecutionPlan::resolve(&cfg, &hw, &q4).is_err());

    // Qwen3.5-35B-MoE (full_attention + 1 MTP layer, 2 KV heads on TP=4): DCP=2 gives exact 2x KV capacity!
    let mut layer_types = Vec::with_capacity(40);
    for i in 0..40 {
        layer_types.push(if (i + 1) % 4 == 0 {
            "full_attention"
        } else {
            "linear_attention"
        });
    }
    let q35_moe = ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "layer_types": layer_types,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "mtp_num_hidden_layers": 1
        }
    }))
    .unwrap();
    assert!(!q35_moe.has_qsa_layers());
    cfg.kv_codec = KvCodecKind::Fp16;
    cfg.max_concurrency = 16;
    cfg.mtp_steps = 4;
    let q35_dcp = SM70ExecutionPlan::resolve_with_dcp(&cfg, &hw, &q35_moe, true).unwrap();
    let q35_nodcp = SM70ExecutionPlan::resolve_with_dcp(&cfg, &hw, &q35_moe, false).unwrap();
    assert_eq!(q35_dcp.dcp_size, 2);
    assert_eq!(
        q35_dcp.vram.kv_block_bytes * 2,
        q35_nodcp.vram.kv_block_bytes
    );
    let dcp_gain = q35_dcp.vram.num_kv_blocks as f64 / q35_nodcp.vram.num_kv_blocks as f64;
    assert!(
        dcp_gain > 1.98 && dcp_gain <= 2.01,
        "expected ~2x DCP KV gain, got {dcp_gain:.3}x"
    );
    // Decoupled physical GDN slots keep C=16 MTP=4 GDN VRAM well under 1.0 GiB (vs 1.50+ GiB legacy).
    assert!(
        q35_dcp.vram.gdn_state_bytes < 800 * 1024 * 1024,
        "expected decoupled GDN VRAM < 800 MiB, got {} MiB",
        q35_dcp.vram.gdn_state_bytes / (1024 * 1024)
    );
}

#[test]
fn live_memory_limits_only_selected_ranks_and_loaded_arena_is_charged_once() {
    let mut hw = full_mesh_v100s(4);
    let cfg = EngineConfig {
        tp_size: 2,
        ..Default::default()
    };
    let resolve =
        |devices: &[DeviceInfo]| SM70ExecutionPlan::resolve(&cfg, devices, &qwen35_dense_cfg());
    let original = resolve(&hw).unwrap().vram;
    hw[3].free_vram_bytes = 0;
    assert_eq!(
        resolve(&hw).unwrap().vram.num_kv_blocks,
        original.num_kv_blocks
    );
    hw[1].free_vram_bytes = 30 * GIB;
    assert_eq!(
        resolve(&hw).unwrap().vram.num_kv_blocks,
        original.num_kv_blocks
    );
    hw[1].free_vram_bytes = 28 * GIB;
    let v = resolve(&hw).unwrap().vram;
    assert!(v.num_kv_blocks < original.num_kv_blocks);
    assert_eq!(v.kv_capacity_tokens, (v.num_kv_blocks - 1) * cfg.block_size);
    let adjusted = v.for_loaded_rank(v.estimated_weights_bytes + GIB, 30 * GIB, cfg.block_size);
    let raw = 28 * GIB
        - v.estimated_weights_bytes
        - GIB
        - v.activation_workspace_bytes
        - v.gdn_state_bytes;
    let blocks = raw / v.kv_block_bytes;
    assert_eq!(adjusted.num_kv_blocks as u64, blocks);
    assert_eq!(adjusted.kv_cache_bytes, blocks * v.kv_block_bytes);
    assert_eq!(
        adjusted.kv_capacity_tokens,
        (blocks as usize - 1) * cfg.block_size
    );
    let tight = v.for_loaded_rank(v.estimated_weights_bytes, 0, cfg.block_size);
    assert!(VramBudget::require_blocks(tight.num_kv_blocks, 16).is_err());
    hw[1].free_vram_bytes = 0;
    assert!(resolve(&hw).is_err());
}

#[test]
fn actual_capacity_checks_explicit_limit_and_auto_excludes_graph_padding() {
    let mut cfg = EngineConfig {
        tp_size: 4,
        max_context: 8192,
        ..Default::default()
    };
    let mut plan =
        SM70ExecutionPlan::resolve(&cfg, &full_mesh_v100s(4), &qwen35_dense_cfg()).unwrap();
    let n = cfg.max_context.div_ceil(cfg.block_size);
    plan.reconcile_context(&cfg, n).unwrap();
    assert!(
        plan.reconcile_context(&cfg, n - 1)
            .unwrap_err()
            .to_string()
            .contains("usable GPU KV")
    );
    cfg.strict_plan = false;
    plan.reconcile_context(&cfg, n - 1).unwrap();
    assert_eq!(plan.max_context, 8192 - cfg.block_size);
    cfg.max_context = 0;
    cfg.strict_plan = true;
    plan.reconcile_context(&cfg, 234).unwrap();
    assert_eq!(plan.max_context, 234 * cfg.block_size);
    assert!(plan.reconcile_context(&cfg, 0).is_err());
}

#[test]
fn rsi_0048_manifest_labels_kv_codec_as_pre_load_estimate() {
    let hw4 = full_mesh_v100s(4);
    let cfg = EngineConfig {
        tp_size: 4,
        ..Default::default()
    };
    let q4 = SM70ExecutionPlan::resolve(&cfg, &hw4, &qwen4_moe_cfg()).unwrap();
    let manifest = q4.manifest_string();
    let kv_line = manifest
        .lines()
        .find(|l| l.contains("[7] KV Codec"))
        .expect("[7] KV Codec line must be present");
    assert!(
        kv_line.contains("pre-load est"),
        "expected pre-load est label on [7] KV Codec line, got: {kv_line}"
    );
    assert!(kv_line.contains(&format!("{} blocks", q4.vram.num_kv_blocks)));
    assert!(kv_line.contains(&format!("{} tokens", q4.vram.kv_capacity_tokens)));
}

#[test]
fn tp2_27b_prefill_chunk_keeps_4096_on_32gb_and_steps_down_without_oom_on_16gb() {
    let hw32 = full_mesh_v100s(2);
    let mut hw16 = full_mesh_v100s(2);
    for dev in &mut hw16 {
        dev.total_vram_bytes = 16 * GIB;
        dev.free_vram_bytes = 15 * GIB + 512 * 1024 * 1024;
    }

    let q35_nvfp4 = qwen35_dense_cfg();
    let mut q38_fp8 = qwen35_dense_cfg();
    q38_fp8.quant_scheme = QuantScheme::Fp8Block;

    // 2x32GB V100: both NVFP4 and FP8 27B keep full prefill_chunk=4096 with >128K FP16 KV!
    let cfg32 = EngineConfig {
        tp_size: 2,
        max_concurrency: 16,
        max_context: 131_072,
        prefill_chunk: 4096,
        mtp_steps: 4,
        ..EngineConfig::default()
    };
    let p32_nvfp4 = SM70ExecutionPlan::resolve(&cfg32, &hw32, &q35_nvfp4).unwrap();
    let p32_fp8 = SM70ExecutionPlan::resolve(&cfg32, &hw32, &q38_fp8).unwrap();
    assert_eq!(p32_nvfp4.prefill_chunk, 4096);
    assert_eq!(p32_fp8.prefill_chunk, 4096);
    assert!(p32_nvfp4.vram.kv_capacity_tokens >= 131_072);
    assert!(p32_fp8.vram.kv_capacity_tokens >= 131_072);

    // 2x16GB V100: NVFP4 27B safely steps down prefill_chunk (4096 -> 2048 at 0.90 util,
    // 4096 -> 1024 at 0.88 util) instead of starving KV or OOMing.
    let cfg16_90 = EngineConfig {
        tp_size: 2,
        max_concurrency: 16,
        max_context: 0,
        prefill_chunk: 4096,
        gpu_memory_util: 0.90,
        mtp_steps: 4,
        ..EngineConfig::default()
    };
    let p16_90 = SM70ExecutionPlan::resolve(&cfg16_90, &hw16, &q35_nvfp4).unwrap();
    assert_eq!(p16_90.prefill_chunk, 2048);
    assert!(p16_90.vram.num_kv_blocks >= 512);
    assert!(p16_90.prefill_lane.chunk_full <= p16_90.prefill_chunk);

    let cfg16_88 = EngineConfig {
        gpu_memory_util: 0.88,
        ..cfg16_90
    };
    let p16_88 = SM70ExecutionPlan::resolve(&cfg16_88, &hw16, &q35_nvfp4).unwrap();
    assert_eq!(p16_88.prefill_chunk, 1024);
    assert!(p16_88.vram.num_kv_blocks >= 512);
    assert!(p16_88.prefill_lane.chunk_full <= p16_88.prefill_chunk);
}
