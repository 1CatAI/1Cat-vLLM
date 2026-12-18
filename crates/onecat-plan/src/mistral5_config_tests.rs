// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)
// params.json & normalized config.json parsing, NoPE rotary_dim=0, DCP=4, accel, Mini-PD & VRAM.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_ops::DeviceInfo;
use serde_json::{Value, json};

use super::{
    estimate_mistral5_down_rep_bytes, estimate_mistral5_lm_qpn_bytes,
    estimate_mistral5_static_m8_bytes, from_mistral_params_value, mistral5_gdp_slot_bytes_per_rank,
    parse_hybrid_layer_pattern,
};
use crate::{
    AccelerationRegistry, CommAccelPolicy, DEFAULT_AUTO_MAX_CONCURRENCY, EngineConfig,
    GemmAccelPolicy, KvCodecKind, LayerKind, LmHeadAccelPolicy, LmHeadTop1Policy, ModelConfig,
    ModelFamily, MoeAccelPolicy, PrefillLanePlan, QuantScheme, SM70ExecutionPlan, SpecAccelPolicy,
};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

const OFFICIAL_PATTERN: &str =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

fn official_nemochonk_params() -> Value {
    json!({
        "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
        "n_heads": 16, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-05,
        "vocab_size": 262144, "tied_embeddings": false, "max_position_embeddings": 1048576,
        "nope": "nope",
        "dsa": {
            "topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0,
            "match_nope": true, "ssmax_scaling": false, "norm_eps": 1e-06,
            "sharing": "off,off,off,off,off,full", "fp8_indexer": true, "fp8_kv_cache": true
        },
        "moe": {
            "num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16,
            "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768,
            "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true, "router_bias_space": "score"
        },
        "vision_encoder": {
            "image_token_id": 10, "image_break_token_id": 12, "image_end_token_id": 13,
            "intermediate_size": 6144, "num_hidden_layers": 30, "num_attention_heads": 16,
            "mm_projector_id": "patch_merge", "spatial_merge_size": 2, "hidden_size": 2048,
            "num_channels": 3, "image_size": 1540, "max_image_size": 1540, "patch_size": 14,
            "rope_theta": 10000.0, "add_pre_mm_projector_layer_norm": true,
            "adapter_bias": false, "projector_gelu_tanh_approximate": true
        },
        "mtp": {
            "n_layers": 1, "depth": 3, "target_activation_layers": "-1",
            "norm_strategy": "megatron", "is_moe": true, "nope": "nope", "shortcut_moe": true,
            "dsa": {
                "topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0,
                "fp8_indexer": true, "fp8_kv_cache": false
            }
        },
        "hybrid_layer_pattern": OFFICIAL_PATTERN,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": true,
        "gdp": {
            "n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64,
            "conv_kernel_size": 4, "output_gate": "mamba2",
            "decay": { "activation": "softplus", "lower_bound": null },
            "num_householder": 3
        },
        "residual": {
            "wide_residual": {
                "num_residuals": 3, "wide_embedding": false, "write_init_scale": 0.01,
                "retention": { "init": 0.999, "max_forget": 0.1 }
            }
        },
        "quantization": {
            "qformat_weight": "fp8_e4m3", "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": true, "block_size_out": 1, "block_size_in": 32,
            "quantize_attn_projections": true, "quantize_indexer_q_projection": true
        },
        "converted": { "PackMxfp4RoutedExperts": true }
    })
}

fn v100_mesh(n: usize, total_vram_bytes: u64, free_vram_bytes: u64, name: &str) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    (0..n as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes,
            free_vram_bytes,
            nvlink_peers_mask: all_bits & !(1u32 << id),
            ecc_uncorrected: 0,
            name: name.to_string(),
        })
        .collect()
}

fn v100_32gb_mesh(n: usize) -> Vec<DeviceInfo> {
    v100_mesh(n, 32 * GIB, 31 * GIB, "Tesla V100-SXM2-32GB")
}

fn v100_16gb_mesh(n: usize) -> Vec<DeviceInfo> {
    v100_mesh(n, 16 * GIB, 15 * GIB + 512 * MIB, "Tesla V100-SXM2-16GB")
}

struct TempModelDir(PathBuf);

impl TempModelDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "onecat_mistral5_{tag}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempModelDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn parses_official_nemochonk_params_json_and_layer_counts() {
    let cfg = from_mistral_params_value(&official_nemochonk_params()).unwrap();
    assert_eq!(cfg.family, ModelFamily::Mistral5);
    assert_eq!(cfg.family.as_str(), "mistral5");
    assert_eq!(cfg.architecture, "Mistral5ForConditionalGeneration");
    assert_eq!(cfg.model_type, "mistral5");
    assert_eq!(cfg.quant_scheme, QuantScheme::Mxfp4);
    assert_eq!(cfg.hidden_size, 3072);
    assert_eq!(cfg.intermediate_size, 12_288);
    assert_eq!(cfg.num_hidden_layers, 72);
    assert_eq!(cfg.num_attention_heads, 16);
    assert_eq!(cfg.num_key_value_heads, 1);
    assert_eq!(cfg.head_dim, 256);
    assert_eq!(cfg.vocab_size, 262_144);
    assert_eq!(cfg.max_position_embeddings, 1_048_576);
    assert!(!cfg.tie_word_embeddings && !cfg.attn_output_gate && !cfg.gemma_rms_norm);
    assert!((cfg.rms_norm_eps - 1e-5).abs() < 1e-8);
    assert_eq!(cfg.partial_rotary_factor, 0.0);
    assert_eq!(cfg.rotary_dim, 0);

    assert_eq!(cfg.hybrid_layer_pattern, OFFICIAL_PATTERN);
    assert_eq!(cfg.layer_types.len(), 72);
    assert_eq!(cfg.num_kv_layers(), 8);
    assert_eq!(cfg.num_full_attention_layers(), 8);
    assert_eq!(cfg.num_gdn_layers(), 32);
    assert_eq!(cfg.num_linear_layers(), 32);
    assert_eq!(cfg.num_moe_ffn_layers(), 28);
    assert_eq!(cfg.num_dense_ffn_layers(), 4);
    assert!(cfg.has_qsa_layers());
    assert_eq!(cfg.layer_types[0], LayerKind::LinearAttention);
    assert_eq!(cfg.layer_types[1], LayerKind::DenseFfn);
    assert_eq!(cfg.layer_types[5], LayerKind::QsaAttention);
    assert_eq!(cfg.layer_types[6], LayerKind::MoeFfn);
    assert_eq!(cfg.layer_types[71], LayerKind::DenseFfn);

    assert_eq!(cfg.linear_num_key_heads, 24);
    assert_eq!(cfg.linear_num_value_heads, 24);
    assert_eq!(cfg.linear_key_head_dim, 128);
    assert_eq!(cfg.linear_value_head_dim, 64);
    assert_eq!(cfg.linear_conv_kernel_dim, 4);
    assert_eq!(cfg.gdp_householder_rank, 3);
    assert_eq!(cfg.num_experts, 512);
    assert_eq!(cfg.num_experts_per_tok, 10);
    assert_eq!(cfg.moe_intermediate_size, 4096);
    assert_eq!(cfg.shared_expert_intermediate_size, 4_096);
    assert_eq!(cfg.moe_latent_dim, 768);
    assert!((cfg.moe_routed_scale - 3.16).abs() < 1e-4);
    assert!((cfg.moe_act_tanh_clamp - 16.0).abs() < 1e-4);
    assert!(cfg.shortcut_moe_pos1 && cfg.norm_topk_prob);

    assert_eq!(cfg.wide_residual_streams, 3);
    assert!((cfg.wide_residual_max_forget - 0.1).abs() < 1e-5);
    assert_eq!(cfg.mtp_num_hidden_layers, 1);
    assert_eq!(cfg.mtp_depth, 3);
    assert_eq!(cfg.dsa_topk, 2048);
    assert_eq!(cfg.dsa_num_heads, 4);
    assert_eq!(cfg.dsa_head_dim, 128);
    assert!((cfg.dsa_norm_eps - 1e-6).abs() < 1e-9);
    assert_eq!(cfg.bos_token_id, Some(1));
    assert_eq!(cfg.eos_token_ids, vec![2]);
    assert!(cfg.has_recurrent_prefix_state(0));
    assert_eq!(mistral5_gdp_slot_bytes_per_rank(&cfg, 4), 7_102_464);
    assert_eq!(mistral5_gdp_slot_bytes_per_rank(&cfg, 1), 28_409_856);
    for tp in [1usize, 2, 4, 8] {
        assert_eq!(SM70ExecutionPlan::resolve_default_dcp_size(&cfg, tp), tp);
    }
}

#[test]
fn detects_nvfp4_repack_variants_and_loads_from_disk_params_json() {
    let mut nv_conv = official_nemochonk_params();
    nv_conv["converted"] = json!({ "PackNvfp4RoutedExperts": true });
    assert_eq!(
        from_mistral_params_value(&nv_conv).unwrap().quant_scheme,
        QuantScheme::Nvfp4
    );

    let mut nv_qfmt = official_nemochonk_params();
    nv_qfmt["converted"] = json!({});
    nv_qfmt["quantization"]["routed_experts_qformat"] = json!("nvfp4");
    assert_eq!(
        from_mistral_params_value(&nv_qfmt).unwrap().quant_scheme,
        QuantScheme::Nvfp4
    );

    let dir = TempModelDir::new("params_only");
    fs::write(
        dir.0.join("params.json"),
        serde_json::to_vec(&official_nemochonk_params()).unwrap(),
    )
    .unwrap();
    fs::write(
        dir.0.join("generation_config.json"),
        serde_json::to_vec(&json!({"eos_token_id": [2, 36]})).unwrap(),
    )
    .unwrap();
    let loaded = ModelConfig::from_model_dir(&dir.0).unwrap();
    assert_eq!(loaded.family, ModelFamily::Mistral5);
    assert_eq!(loaded.quant_scheme, QuantScheme::Mxfp4);
    assert_eq!(loaded.eos_token_ids, vec![2, 36]);
    assert_eq!(loaded.sources.model_dir, dir.0);

    assert!(parse_hybrid_layer_pattern("M*E", 4).is_err());
    assert!(parse_hybrid_layer_pattern("M*X-", 4).is_err());
}

#[test]
fn parses_normalized_config_json_and_preserves_nope_rotary_dim_zero() {
    let norm = ModelConfig::from_json_value(&json!({
        "architectures": ["Mistral5ForConditionalGeneration"],
        "model_type": "mistral5",
        "quantization_config": {
            "quant_method": "nvfp4",
            "use_ue8m0_for_qscales": true,
            "routed_experts_qformat": "nvfp4"
        },
        "vocab_size": 262144, "hidden_size": 3072, "intermediate_size": 12288,
        "num_hidden_layers": 72, "num_attention_heads": 16, "num_key_value_heads": 1,
        "head_dim": 256, "max_position_embeddings": 1048576, "partial_rotary_factor": 0.0,
        "hybrid_layer_pattern": OFFICIAL_PATTERN,
        "linear_num_key_heads": 24, "linear_num_value_heads": 24,
        "linear_key_head_dim": 128, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4,
        "gdp_householder_rank": 3, "num_experts": 512, "num_experts_per_tok": 10,
        "moe_intermediate_size": 4096, "shared_expert_intermediate_size": 4096,
        "moe_latent_dim": 768, "moe_routed_scale": 3.16, "moe_act_tanh_clamp": 16.0,
        "shortcut_moe_pos1": true, "wide_residual_streams": 3, "wide_residual_max_forget": 0.1,
        "mtp_num_hidden_layers": 1, "mtp_depth": 3,
        "dsa_topk": 2048, "dsa_num_heads": 4, "dsa_head_dim": 128, "dsa_norm_eps": 1e-6
    }))
    .unwrap();
    assert_eq!(norm.family, ModelFamily::Mistral5);
    assert_eq!(norm.quant_scheme, QuantScheme::Nvfp4);
    assert_eq!(norm.rotary_dim, 0);
    assert_eq!(norm.num_kv_layers(), 8);
    assert_eq!(norm.num_linear_layers(), 32);
    assert_eq!(norm.num_moe_ffn_layers(), 28);
    assert_eq!(norm.num_dense_ffn_layers(), 4);
    assert_eq!(norm.bos_token_id, Some(1));
    assert_eq!(norm.eos_token_ids, vec![2]);

    let round: ModelConfig = serde_json::from_str(&serde_json::to_string(&norm).unwrap()).unwrap();
    assert_eq!(round.hybrid_layer_pattern, OFFICIAL_PATTERN);
    assert_eq!(round.gdp_householder_rank, 3);
    assert_eq!(round.moe_latent_dim, 768);
    assert_eq!(round.wide_residual_streams, 3);
    assert_eq!(round.mtp_depth, 3);

    // Non-Mistral5 model with `partial_rotary_factor = 0.0` also gets `rotary_dim == 0`.
    let nope_dense = ModelConfig::from_json_value(&json!({
        "architectures": ["LlamaForCausalLM"], "model_type": "llama",
        "num_hidden_layers": 2, "head_dim": 128, "partial_rotary_factor": 0.0
    }))
    .unwrap();
    assert_eq!(nope_dense.rotary_dim, 0);
}

#[test]
fn resolves_tp4_dcp4_mxfp4_nvfp4_mtp3_minipd_and_kv_codecs() {
    let hw4 = v100_32gb_mesh(4);
    let mxfp4 = from_mistral_params_value(&official_nemochonk_params()).unwrap();

    let auto_cfg = EngineConfig {
        tp_size: 4,
        max_context: 0,
        max_concurrency: 0,
        mtp_steps: 4,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&auto_cfg, &hw4, &mxfp4).unwrap();
    assert_eq!(plan.model_family, ModelFamily::Mistral5);
    assert_eq!(plan.dcp_size, 4);
    assert_eq!(
        (0..4).map(|r| plan.dcp_rank(r)).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(plan.max_concurrency, DEFAULT_AUTO_MAX_CONCURRENCY);
    assert_eq!(plan.max_context, 1_048_576);
    assert_eq!(plan.mtp_steps, 3);
    assert!(plan.spec_dynamic);
    assert_eq!(plan.accel.gemm.policy, GemmAccelPolicy::Fp8Qpn8);
    assert_eq!(plan.accel.moe.policy, MoeAccelPolicy::Mxfp4QpnOverlap);
    assert_eq!(plan.accel.lm_head.policy, LmHeadAccelPolicy::Fp16Sharded);
    assert_eq!(
        plan.accel.lm_head_top1.policy,
        LmHeadTop1Policy::P2pLl1HopTop1x
    );
    assert_eq!(plan.accel.comm.policy, CommAccelPolicy::P2pLl1Rtt);
    assert_eq!(plan.accel.spec.policy, SpecAccelPolicy::MtpAutoregressive);
    assert_eq!(plan.kernels.ssm, "sm70_gdp_householder_fused");
    assert_eq!(plan.kernels.moe, "sm70_moe_fused_mxfp4");
    assert_eq!(
        plan.kernels.attention,
        "flash_v100_paged_sm70 + dsa_sparse_nope_dcp"
    );
    assert!(plan.prefill_lane.enabled);
    assert_eq!(plan.prefill_lane.chunk_full, 4096);
    assert_eq!(plan.prefill_lane.chunk_restricted, 2048);
    assert_eq!(plan.prefill_lane.restricted_sms, 48);
    assert_eq!(plan.prefill_lane.decode_reserved_sms(), 32);
    assert_eq!(plan.vram.kv_block_bytes, 41_760);
    assert!(plan.manifest_string().contains("DCP=4"));

    // Explicit DCP=1 yields exact 4x KV block bytes; supported KV codecs scale strictly.
    let nodcp = SM70ExecutionPlan::resolve_with_dcp(&auto_cfg, &hw4, &mxfp4, false).unwrap();
    assert_eq!(nodcp.dcp_size, 1);
    assert_eq!(nodcp.vram.kv_block_bytes, 4 * plan.vram.kv_block_bytes);

    let fp8_plan = SM70ExecutionPlan::resolve(
        &EngineConfig {
            kv_codec: KvCodecKind::Fp8E4m3,
            ..auto_cfg.clone()
        },
        &hw4,
        &mxfp4,
    )
    .unwrap();
    let int8_plan = SM70ExecutionPlan::resolve(
        &EngineConfig {
            kv_codec: KvCodecKind::Int8PerTokenHead,
            ..auto_cfg.clone()
        },
        &hw4,
        &mxfp4,
    )
    .unwrap();
    assert_eq!(fp8_plan.vram.kv_block_bytes, 25_632);
    assert_eq!(int8_plan.vram.kv_block_bytes, 25_632);
    assert_eq!(
        int8_plan.kernels.attention,
        "flash_v100_paged_sm70 + dsa_sparse_int8"
    );
    assert!(fp8_plan.vram.num_kv_blocks > plan.vram.num_kv_blocks);

    // NVFP4 repack variant selects NVFP4 GEMM & MoE policies; MTP=0 disables draft cleanly.
    let mut nv_val = official_nemochonk_params();
    nv_val["converted"] = json!({ "PackNvfp4RoutedExperts": true });
    let nvfp4 = from_mistral_params_value(&nv_val).unwrap();
    let nv_plan = SM70ExecutionPlan::resolve(
        &EngineConfig {
            mtp_steps: 0,
            ..auto_cfg
        },
        &hw4,
        &nvfp4,
    )
    .unwrap();
    assert_eq!(
        nv_plan.accel.gemm.policy,
        GemmAccelPolicy::Nvfp4Qpn2DirectPush
    );
    assert_eq!(nv_plan.accel.moe.policy, MoeAccelPolicy::FusedNvfp4);
    assert_eq!(nv_plan.mtp_steps, 0);
    assert!(!nv_plan.spec_dynamic);
    assert_eq!(nv_plan.vram.kv_block_bytes, 37_120);
}

#[test]
fn budgets_realistic_4x32gb_and_4x16gb_vram_and_exact_kv_indexer_bytes() {
    let hw32 = v100_32gb_mesh(4);
    let hw16 = v100_16gb_mesh(4);
    let mxfp4 = from_mistral_params_value(&official_nemochonk_params()).unwrap();
    let cfg_c64 = EngineConfig {
        tp_size: 4,
        max_concurrency: 64,
        mtp_steps: 3,
        ..EngineConfig::default()
    };

    // 1. Exact per-rank component formulas matching runtime `buffers.rs`, `runner.rs`, `m8_pack.rs`.
    assert_eq!(
        estimate_mistral5_down_rep_bytes(&cfg_c64, &mxfp4, 1),
        522 * MIB
    );
    assert_eq!(
        estimate_mistral5_down_rep_bytes(&cfg_c64, &mxfp4, 0),
        504 * MIB
    );
    assert_eq!(
        estimate_mistral5_lm_qpn_bytes(&cfg_c64, &mxfp4, 10 * GIB),
        297 * MIB
    );
    assert_eq!(
        estimate_mistral5_lm_qpn_bytes(&cfg_c64, &mxfp4, 2 * GIB + 200 * MIB),
        195 * MIB
    );
    assert_eq!(estimate_mistral5_lm_qpn_bytes(&cfg_c64, &mxfp4, GIB), 0);
    assert_eq!(
        estimate_mistral5_static_m8_bytes(&cfg_c64, &mxfp4, 1, 13 * GIB),
        1_985_052_672
    );
    assert_eq!(
        estimate_mistral5_static_m8_bytes(&cfg_c64, &mxfp4, 1, 6 * GIB),
        0
    );

    // 2. 4x32GB C=64 MTP3 honestly budgets physical candidate GDP slots (spec_b * (mtp_steps + 1)),
    //    down_rep_res, QPN8/QPN4 LM head, and static M8 packs.
    let plan32_mtp3 = SM70ExecutionPlan::resolve(&cfg_c64, &hw32, &mxfp4).unwrap();
    let plan32_mtp0 = SM70ExecutionPlan::resolve(
        &EngineConfig {
            mtp_steps: 0,
            ..cfg_c64.clone()
        },
        &hw32,
        &mxfp4,
    )
    .unwrap();
    let gdp_slot = mistral5_gdp_slot_bytes_per_rank(&mxfp4, 4);
    let min_base_gdp_c64_mtp3 = ((64 + 5 + 64 * 4) as u64) * gdp_slot;
    assert!(plan32_mtp3.vram.gdn_state_bytes >= min_base_gdp_c64_mtp3);
    assert!(plan32_mtp3.vram.gdn_state_bytes > plan32_mtp0.vram.gdn_state_bytes + 1_000 * MIB);
    assert!(plan32_mtp3.vram.activation_workspace_bytes >= 522 * MIB + 297 * MIB + 1_985_052_672);
    assert_eq!(plan32_mtp3.vram.kv_block_bytes / 16, 2_610);

    // 3. Exact indexer scale bytes `(dsa_head_dim / 64) * 4` (= 8B at d=128, 16B at d=256).
    let mut wide_idx_val = official_nemochonk_params();
    wide_idx_val["dsa"]["head_dim"] = json!(256);
    let wide_idx = from_mistral_params_value(&wide_idx_val).unwrap();
    let wide_plan = SM70ExecutionPlan::resolve(&cfg_c64, &hw32, &wide_idx).unwrap();
    assert_eq!(wide_plan.vram.kv_block_bytes, 46_656);
    assert_eq!(
        wide_plan.vram.kv_block_bytes - plan32_mtp3.vram.kv_block_bytes,
        4_896
    );

    // 4. 4x16GB: full 95B checkpoint fails cleanly (insufficient VRAM); a 256-expert text-only
    //    variant fits, clamps `spec_b` to 32 (< 24 GiB), skips static M8, and still budgets
    //    down_rep_res + QPN8/QPN4 + 32*(3+1) physical candidate GDP slots.
    assert!(SM70ExecutionPlan::resolve(&cfg_c64, &hw16, &mxfp4).is_err());
    let mut small16_val = official_nemochonk_params();
    small16_val["vision_encoder"] = Value::Null;
    small16_val["moe"]["num_experts"] = json!(256);
    let small16 = from_mistral_params_value(&small16_val).unwrap();
    let plan16 = SM70ExecutionPlan::resolve(&cfg_c64, &hw16, &small16).unwrap();
    let min_base_gdp_16 = ((64 + 5 + 32 * 4) as u64) * gdp_slot;
    assert!(plan16.vram.gdn_state_bytes >= min_base_gdp_16);
    assert!(plan16.vram.gdn_state_bytes < min_base_gdp_c64_mtp3);
    assert!(plan16.vram.activation_workspace_bytes >= 479 * MIB + 297 * MIB);
    assert!(
        plan16.vram.activation_workspace_bytes + 1_500 * MIB
            < plan32_mtp3.vram.activation_workspace_bytes
    );
    assert!(plan16.vram.num_kv_blocks >= 16);

    // 5. Mistral 5 Mini-PD v2 restricted chunk sizing: 2048 on 32 GiB GPUs (capped by
    //    `chunk_full`), staying at 1024 on 16 GiB GPUs.
    let lane32 = PrefillLanePlan::resolve_for_plan(&cfg_c64, &hw32[0], &mxfp4, true, 8 * GIB);
    assert!(lane32.enabled);
    assert_eq!(lane32.chunk_full, 4096);
    assert_eq!(lane32.chunk_restricted, 2048);

    let cfg_cap1024 = EngineConfig {
        prefill_chunk: 1024,
        ..cfg_c64.clone()
    };
    let lane32_cap =
        PrefillLanePlan::resolve_for_plan(&cfg_cap1024, &hw32[0], &mxfp4, true, 8 * GIB);
    assert!(lane32_cap.enabled);
    assert_eq!(lane32_cap.chunk_full, 1024);
    assert_eq!(lane32_cap.chunk_restricted, 1024);

    let lane16 = PrefillLanePlan::resolve_for_plan(&cfg_c64, &hw16[0], &small16, true, 8 * GIB);
    assert!(lane16.enabled);
    assert_eq!(lane16.chunk_full, 2048);
    assert_eq!(lane16.chunk_restricted, 1024);
}

#[test]
fn rejects_unsupported_kv_codecs_pp_and_dflash2_fail_fast() {
    let hw4 = v100_32gb_mesh(4);
    let mxfp4 = from_mistral_params_value(&official_nemochonk_params()).unwrap();
    let base_cfg = EngineConfig {
        tp_size: 4,
        mtp_steps: 3,
        ..EngineConfig::default()
    };

    // 1. Reject 4-bit KV codecs (`tq4_nc`, `nvfp4_planar`) instead of silently falling back to FP16.
    for bad_codec in [KvCodecKind::Tq4Nc, KvCodecKind::Nvfp4Planar] {
        let err = SM70ExecutionPlan::resolve(
            &EngineConfig {
                kv_codec: bad_codec,
                ..base_cfg.clone()
            },
            &hw4,
            &mxfp4,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("fp16"), "missing fp16 in: {err}");
        assert!(err.contains("fp8"), "missing fp8 in: {err}");
        assert!(err.contains("int8"), "missing int8 in: {err}");
    }

    // 2. Reject `pp_size > 1` when `!family.supports_pipeline_parallel()`.
    let pp_err = SM70ExecutionPlan::resolve(
        &EngineConfig {
            tp_size: 4,
            pp_size: 2,
            ..base_cfg.clone()
        },
        &hw4,
        &mxfp4,
    )
    .unwrap_err()
    .to_string();
    assert!(
        pp_err.contains("pipeline parallelism") && pp_err.contains("mistral5"),
        "unexpected pp error: {pp_err}"
    );

    // 3. Reject external DFlash2 on Mistral 5 in both `SM70ExecutionPlan` and `AccelerationRegistry`.
    let mut with_df = mxfp4.clone();
    with_df.has_dflash2 = true;
    let df_err = SM70ExecutionPlan::resolve(&base_cfg, &hw4, &with_df)
        .unwrap_err()
        .to_string();
    assert!(
        df_err.contains("MTP3") && df_err.contains("DFlash2"),
        "unexpected dflash2 plan error: {df_err}"
    );
    let accel = AccelerationRegistry::resolve(&base_cfg, &hw4, &with_df);
    assert_eq!(accel.spec.policy, SpecAccelPolicy::None);
    assert!(!accel.spec.active);
    assert_eq!(accel.spec_draft_steps, 0);
    assert!(accel.spec.reason.contains("MTP3"));
}
