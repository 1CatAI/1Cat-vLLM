// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Unit tests for exact Qwen4/Flash-Next VRAM budgeting, VRAM-aware default
// concurrency (`RSI-0094`), explicit override preservation, and actionable capacity warnings.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use onecat_ops::DeviceInfo;
use serde_json::json;

use crate::{
    DEFAULT_AUTO_MAX_CONCURRENCY, EngineConfig, KvCodecKind, ModelConfig, SM70ExecutionPlan,
    format_tight_capacity_warning,
};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

fn v100_ecc_on_32gb(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    // Exact ECC-ON 32GB V100 physical VRAM observed on Node01/02/04 (31.73 GiB).
    let total = 34_069_626_880u64;
    let free = 33_600_000_000u64;
    (0..n as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: total,
            free_vram_bytes: free,
            nvlink_peers_mask: all_bits & !(1u32 << id),
            p2p_peers_mask: all_bits & !(1u32 << id),
            peer_atomic_mask: all_bits & !(1u32 << id),
            can_map_host_memory: true,
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".to_string(),
        })
        .collect()
}

fn v100_16gb(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    (0..n as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 16 * GIB,
            free_vram_bytes: 15 * GIB + 512 * MIB,
            nvlink_peers_mask: all_bits & !(1u32 << id),
            p2p_peers_mask: all_bits & !(1u32 << id),
            peer_atomic_mask: all_bits & !(1u32 << id),
            can_map_host_memory: true,
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-16GB".to_string(),
        })
        .collect()
}

fn write_fake_onecw(pack_dir: &Path, arena_bytes: u64, tensors: &[(&str, &str, &str)]) {
    fs::create_dir_all(pack_dir).unwrap();
    let tensor_json: Vec<_> = tensors
        .iter()
        .map(|(name, dtype, layout)| {
            json!({
                "name": name,
                "offset": 0,
                "nbytes": 256,
                "dtype": dtype,
                "layout": layout,
                "shape": [1]
            })
        })
        .collect();
    let manifest = serde_json::to_vec(&json!({
        "format": "1cw_v1",
        "model_arch": "qwen4_moe",
        "rank": 0,
        "world_size": 4,
        "tp_size": 4,
        "pp_size": 1,
        "arena_bytes": arena_bytes,
        "data_bytes": 0,
        "tensors": tensor_json
    }))
    .unwrap();
    let mut hdr = [0u8; 80];
    hdr[0..8].copy_from_slice(b"1CW00001");
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&80u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&80u64.to_le_bytes());
    hdr[24..32].copy_from_slice(&(manifest.len() as u64).to_le_bytes());
    let data_off = (80u64 + manifest.len() as u64).next_multiple_of(4096);
    hdr[32..40].copy_from_slice(&data_off.to_le_bytes());
    let mut buf = Vec::with_capacity(data_off as usize);
    buf.extend_from_slice(&hdr);
    buf.extend_from_slice(&manifest);
    buf.resize(data_off as usize, 0);
    fs::write(pack_dir.join("rank0.1cw"), buf).unwrap();
}

fn flash_next_model_cfg() -> ModelConfig {
    let mut layer_types = Vec::with_capacity(48);
    for i in 0..48 {
        layer_types.push(if (i + 1) % 4 == 0 {
            "qsa_attention"
        } else {
            "linear_attention"
        });
    }
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "quantization_config": {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2560,
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "max_position_embeddings": 262144,
            "layer_types": layer_types,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "mtp_num_hidden_layers": 1
        }
    }))
    .unwrap()
}

fn qwen25_7b_awq_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128},
        "vocab_size": 152064,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "max_position_embeddings": 32768
    }))
    .unwrap()
}

fn qwen4_35b_cfg(nvfp4: bool) -> ModelConfig {
    let qc = if nvfp4 {
        json!({"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized"})
    } else {
        json!({"quant_method": "fp8", "weight_block_size": [128, 128]})
    };
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": qc,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "max_position_embeddings": 262144,
            "full_attention_interval": 4,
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
    .unwrap()
}

fn qwen35_27b_nvfp4_cfg() -> ModelConfig {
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
            "max_position_embeddings": 262144,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "mtp_num_hidden_layers": 1
        }
    }))
    .unwrap()
}

#[test]
fn rsi_0094_flash_next_auto_concurrency_matches_exact_arena_and_preserves_overrides() {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let tmp = std::env::temp_dir().join(format!(
        "onecat_rsi0094_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&tmp);
    // Exact Flash-Next rank0 arena size from Node04/Node01 (`23,821,057,280 B = 22,717.5 MiB`).
    let arena_bytes = 23_821_057_280u64;
    write_fake_onecw(
        &tmp,
        arena_bytes,
        &[
            ("hyper_connection_mixer.hc_norm.weight", "fp16", "row_major"),
            (
                "layers.3.self_attn.indexer.index_qk_proj.weight",
                "fp16",
                "row_major",
            ),
            ("mtp.fc_embedding.weight", "fp16", "row_major"),
            ("mtp.layers.0.self_attn.q_proj.weight", "fp16", "row_major"),
        ],
    );

    let hw = v100_ecc_on_32gb(4);
    let model = flash_next_model_cfg();

    // 1. Default auto (`max_concurrency = 0`): resolves to 16 (NOT 64 and NOT downgraded to 4),
    //    preserves FP16 KV, full 262,144 context, Mini-PD chunk_full=4096, and exact ~300K KV!
    let auto_cfg = EngineConfig {
        pack_dir: tmp.clone(),
        tp_size: 4,
        max_context: 0,
        max_concurrency: 0,
        kv_codec: KvCodecKind::Fp16,
        mtp_steps: 4,
        ..EngineConfig::default()
    };
    let auto_plan = SM70ExecutionPlan::resolve(&auto_cfg, &hw, &model).unwrap();
    assert_eq!(auto_plan.max_concurrency, 16);
    assert_eq!(auto_plan.kv_codec, KvCodecKind::Fp16);
    assert_eq!(auto_plan.max_context, 262_144);
    assert_eq!(auto_plan.vram.estimated_weights_bytes, arena_bytes);
    assert!(auto_plan.prefill_lane.enabled);
    assert_eq!(auto_plan.prefill_lane.chunk_full, 4096);
    assert!(
        (285_000..=320_000).contains(&auto_plan.vram.kv_capacity_tokens),
        "expected tight pre-load KV match around ~299K, got {}",
        auto_plan.vram.kv_capacity_tokens
    );

    // 2. Explicit `--max-concurrency 4`: matches Node04 actual 405,344 within ~1%!
    let c4_plan = SM70ExecutionPlan::resolve(
        &EngineConfig {
            max_concurrency: 4,
            ..auto_cfg.clone()
        },
        &hw,
        &model,
    )
    .unwrap();
    assert_eq!(c4_plan.max_concurrency, 4);
    assert_eq!(c4_plan.max_context, 262_144);
    assert_eq!(c4_plan.kv_codec, KvCodecKind::Fp16);
    assert!(
        (395_000..=415_000).contains(&c4_plan.vram.kv_capacity_tokens),
        "expected C=4 KV close to 405,344, got {}",
        c4_plan.vram.kv_capacity_tokens
    );

    // 3. Explicit `--max-concurrency 64`: MUST be respected verbatim and never silently change KV.
    //    Because true pre-lane free VRAM is ~2.04 GiB, Mini-PD cleanly disables instead of
    //    starving KV down to 100K/0 prefix slots!
    let c64_plan = SM70ExecutionPlan::resolve(
        &EngineConfig {
            max_concurrency: 64,
            ..auto_cfg.clone()
        },
        &hw,
        &model,
    )
    .unwrap();
    assert_eq!(c64_plan.max_concurrency, 64);
    assert_eq!(c64_plan.kv_codec, KvCodecKind::Fp16);
    assert!(!c64_plan.prefill_lane.enabled);
    assert_eq!(c64_plan.max_context, 262_144);
    assert!(c64_plan.vram.kv_capacity_tokens >= 262_144);

    // 4. Raw pre-pack (no rank0.1cw): analytic estimate still auto-sizes cleanly to <= 16.
    let raw_plan = SM70ExecutionPlan::resolve(
        &EngineConfig {
            pack_dir: Default::default(),
            ..auto_cfg
        },
        &hw,
        &model,
    )
    .unwrap();
    assert!(
        (8..=16).contains(&raw_plan.max_concurrency),
        "expected raw Flash-Next auto concurrency in 8..=16, got {}",
        raw_plan.max_concurrency
    );
    assert_eq!(raw_plan.max_context, 262_144);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn rsi_0094_non_regression_7b_27b_35b_keep_default_64_concurrency() {
    let hw32_4 = v100_ecc_on_32gb(4);
    let hw32_2 = v100_ecc_on_32gb(2);
    let hw16_4 = v100_16gb(4);

    let auto_tp4 = EngineConfig {
        tp_size: 4,
        max_context: 0,
        max_concurrency: 0,
        kv_codec: KvCodecKind::Fp16,
        ..EngineConfig::default()
    };

    // 7B AWQ TP4 and TP2 stay at 64.
    let p_7b_tp4 = SM70ExecutionPlan::resolve(&auto_tp4, &hw32_4, &qwen25_7b_awq_cfg()).unwrap();
    assert_eq!(p_7b_tp4.max_concurrency, DEFAULT_AUTO_MAX_CONCURRENCY);
    assert_eq!(p_7b_tp4.max_context, 32_768);
    let p_7b_tp2 = SM70ExecutionPlan::resolve(
        &EngineConfig {
            tp_size: 2,
            ..auto_tp4.clone()
        },
        &hw32_2,
        &qwen25_7b_awq_cfg(),
    )
    .unwrap();
    assert_eq!(p_7b_tp2.max_concurrency, DEFAULT_AUTO_MAX_CONCURRENCY);

    // 27B NVFP4 TP4 & TP2 on 32GB stay at 64 with full 262,144 context.
    let p_27b_tp4 =
        SM70ExecutionPlan::resolve(&auto_tp4, &hw32_4, &qwen35_27b_nvfp4_cfg()).unwrap();
    assert_eq!(p_27b_tp4.max_concurrency, DEFAULT_AUTO_MAX_CONCURRENCY);
    assert_eq!(p_27b_tp4.max_context, 262_144);
    let p_27b_tp2 = SM70ExecutionPlan::resolve(
        &EngineConfig {
            tp_size: 2,
            ..auto_tp4.clone()
        },
        &hw32_2,
        &qwen35_27b_nvfp4_cfg(),
    )
    .unwrap();
    assert_eq!(p_27b_tp2.max_concurrency, DEFAULT_AUTO_MAX_CONCURRENCY);
    assert_eq!(p_27b_tp2.max_context, 262_144);

    // 35B FP8 on 4x32GB and 35B NVFP4 on 4x16GB stay at 64 with full 262,144 context.
    let p_35b_fp8 = SM70ExecutionPlan::resolve(&auto_tp4, &hw32_4, &qwen4_35b_cfg(false)).unwrap();
    assert_eq!(p_35b_fp8.max_concurrency, DEFAULT_AUTO_MAX_CONCURRENCY);
    assert_eq!(p_35b_fp8.max_context, 262_144);
    let p_35b_nv16 = SM70ExecutionPlan::resolve(&auto_tp4, &hw16_4, &qwen4_35b_cfg(true)).unwrap();
    assert_eq!(p_35b_nv16.max_concurrency, DEFAULT_AUTO_MAX_CONCURRENCY);
    assert_eq!(p_35b_nv16.max_context, 262_144);
}

#[test]
fn tight_capacity_warnings_report_actionable_fixes_only_when_constrained() {
    // Healthy default: no warning.
    assert!(
        format_tight_capacity_warning(
            true,
            true,
            false,
            16,
            0,
            262_144,
            262_144,
            18,
            KvCodecKind::Fp16
        )
        .is_none()
    );
    // Zero prefix GDN slots: concrete fix commands included.
    let w0 = format_tight_capacity_warning(
        true,
        true,
        true,
        64,
        0,
        262_144,
        100_608,
        0,
        KvCodecKind::Fp16,
    )
    .unwrap();
    assert!(w0.contains("0 GDN prefix snapshot slots"));
    assert!(w0.contains("--max-concurrency 16"));
    assert!(w0.contains("--kv-codec int8"));

    // Context clamped below native: concrete fix commands included.
    let wc = format_tight_capacity_warning(
        false,
        true,
        true,
        64,
        0,
        262_144,
        100_608,
        0,
        KvCodecKind::Int8PerTokenHead,
    )
    .unwrap();
    assert!(wc.contains("clamped below model native 262144"));
    assert!(!wc.contains("--kv-codec int8"));

    // Explicit concurrency higher than warm prefix streams: warns cleanly.
    let ww = format_tight_capacity_warning(
        true,
        true,
        true,
        64,
        0,
        262_144,
        262_144,
        8,
        KvCodecKind::Fp16,
    )
    .unwrap();
    assert!(ww.contains("warm_prefix_streams=8"));
    assert!(ww.contains("--max-concurrency 64"));
}

#[test]
fn rsi_0094_dflash2_config_meta_kv_heads_prevent_fp16_prefix_starvation() {
    static SEQ: AtomicU64 = AtomicU64::new(100);
    let tmp = std::env::temp_dir().join(format!(
        "onecat_rsi0094_df_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    // Exact Flash-Next DFlash2 pack (`flashpack.05avnDhE`): arena=22,838,847,744 B,
    // dflash2.config_meta = [5, 2560, 7680, 32, 8, 128, 8, ...] -> 188 KiB/block FP16.
    let meta_i32s: [i32; 8] = [5, 2560, 7680, 32, 8, 128, 8, 248077];
    let mut meta_bytes = Vec::with_capacity(32);
    for v in meta_i32s {
        meta_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let manifest = serde_json::to_vec(&json!({
        "format": "1cw_v1",
        "model_arch": "qwen4_moe",
        "rank": 0,
        "world_size": 4,
        "tp_size": 4,
        "pp_size": 1,
        "arena_bytes": 22_838_847_744u64,
        "data_bytes": 32u64,
        "tensors": [
            {"name": "hyper_connection_mixer.hc_norm.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]},
            {"name": "layers.3.self_attn.indexer.index_qk_proj.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]},
            {"name": "dflash2.config_meta", "offset": 0, "nbytes": 32, "dtype": "int32", "layout": "row_major", "shape": [8]},
            {"name": "dflash2.fc.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]}
        ]
    }))
    .unwrap();
    let mut hdr = [0u8; 80];
    hdr[0..8].copy_from_slice(b"1CW00001");
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&80u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&80u64.to_le_bytes());
    hdr[24..32].copy_from_slice(&(manifest.len() as u64).to_le_bytes());
    let data_off = (80u64 + manifest.len() as u64).next_multiple_of(4096);
    hdr[32..40].copy_from_slice(&data_off.to_le_bytes());
    hdr[40..48].copy_from_slice(&32u64.to_le_bytes());
    let mut buf = Vec::with_capacity(data_off as usize + 32);
    buf.extend_from_slice(&hdr);
    buf.extend_from_slice(&manifest);
    buf.resize(data_off as usize, 0);
    buf.extend_from_slice(&meta_bytes);
    fs::write(tmp.join("rank0.1cw"), &buf).unwrap();

    let hw = v100_ecc_on_32gb(4);
    let mut model = flash_next_model_cfg();
    model.has_dflash2 = true;
    let cfg = EngineConfig {
        pack_dir: tmp.clone(),
        tp_size: 4,
        max_context: 0,
        max_concurrency: 0,
        kv_codec: KvCodecKind::Fp16,
        mtp_steps: 7,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw, &model).unwrap();
    assert_eq!(plan.vram.kv_block_bytes, 188 * 1024);
    assert_eq!(plan.max_concurrency, 8);
    assert_eq!(plan.max_context, 262_144);
    assert!(plan.vram.kv_capacity_tokens >= 262_144);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn qwen4_budget_syncs_tq4_nc_dflash2_int8_and_sliding_ring() {
    static SEQ: AtomicU64 = AtomicU64::new(200);
    let tmp = std::env::temp_dir().join(format!(
        "onecat_q4_tq4_ring_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    // 11-int32 dflash2.config_meta with meta[10] = 2048 sliding window.
    let meta_i32s: [i32; 11] = [5, 2560, 7680, 32, 8, 128, 8, 248077, 4, 16, 2048];
    let mut meta_bytes = Vec::with_capacity(44);
    for v in meta_i32s {
        meta_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let manifest = serde_json::to_vec(&json!({
        "format": "1cw_v1",
        "model_arch": "qwen4_moe",
        "rank": 0,
        "world_size": 4,
        "tp_size": 4,
        "pp_size": 1,
        "arena_bytes": 22_838_847_744u64,
        "data_bytes": 44u64,
        "tensors": [
            {"name": "hyper_connection_mixer.hc_norm.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]},
            {"name": "layers.3.self_attn.indexer.index_qk_proj.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]},
            {"name": "dflash2.config_meta", "offset": 0, "nbytes": 44, "dtype": "int32", "layout": "row_major", "shape": [11]},
            {"name": "dflash2.fc.weight", "offset": 0, "nbytes": 256, "dtype": "fp16", "layout": "row_major", "shape": [1]}
        ]
    }))
    .unwrap();
    let mut hdr = [0u8; 80];
    hdr[0..8].copy_from_slice(b"1CW00001");
    hdr[8..12].copy_from_slice(&1u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&80u32.to_le_bytes());
    hdr[16..24].copy_from_slice(&80u64.to_le_bytes());
    hdr[24..32].copy_from_slice(&(manifest.len() as u64).to_le_bytes());
    let data_off = (80u64 + manifest.len() as u64).next_multiple_of(4096);
    hdr[32..40].copy_from_slice(&data_off.to_le_bytes());
    hdr[40..48].copy_from_slice(&44u64.to_le_bytes());
    let mut buf = Vec::with_capacity(data_off as usize + 44);
    buf.extend_from_slice(&hdr);
    buf.extend_from_slice(&manifest);
    buf.resize(data_off as usize, 0);
    buf.extend_from_slice(&meta_bytes);
    fs::write(tmp.join("rank0.1cw"), &buf).unwrap();

    let mut model = flash_next_model_cfg();
    model.has_dflash2 = true;

    // 1. NVLink + Mini-PD enabled + C=8 -> BOTH Mini-PD v2 AND DFlash2 2048 sliding ring activate,
    //    dropping per-block cost to main TQ4-NC + QSA idx = 37,632 B and expanding resident KV pool!
    let hw_nv = v100_ecc_on_32gb(4);
    let cfg_nv_ring = EngineConfig {
        pack_dir: tmp.clone(),
        tp_size: 4,
        max_context: 262_144,
        max_concurrency: 8,
        kv_codec: KvCodecKind::Tq4Nc,
        mtp_steps: 7,
        ..EngineConfig::default()
    };
    let plan_nv_ring = SM70ExecutionPlan::resolve(&cfg_nv_ring, &hw_nv, &model).unwrap();
    assert!(plan_nv_ring.prefill_lane.enabled);
    assert_eq!(plan_nv_ring.vram.kv_block_bytes, 37_632);
    assert!(
        plan_nv_ring.vram.num_kv_blocks > 70_000,
        "expected Flash-Next TQ4-NC + Mini-PD + DFlash2 ring > 70K blocks, got {}",
        plan_nv_ring.vram.num_kv_blocks
    );

    // 2. Even at C=32 with Mini-PD enabled, DFlash2 2048 sliding ring stays active and drops
    //    per-block cost from 79,872 B to 37,632 B.
    let cfg_nv_c32 = EngineConfig {
        pack_dir: tmp.clone(),
        tp_size: 4,
        max_context: 262_144,
        max_concurrency: 32,
        kv_codec: KvCodecKind::Tq4Nc,
        mtp_steps: 7,
        ..EngineConfig::default()
    };
    let plan_nv_c32 = SM70ExecutionPlan::resolve(&cfg_nv_c32, &hw_nv, &model).unwrap();
    assert!(plan_nv_c32.prefill_lane.enabled);
    assert_eq!(plan_nv_c32.vram.kv_block_bytes, 37_632);

    // 3. Explicit NCCL backend (Mini-PD disabled) + C=8 -> DFlash2 2048 sliding ring activates
    //    with even more KV blocks (> 100K) since lane scratch is not reserved.
    let cfg_nccl = EngineConfig {
        pack_dir: tmp.clone(),
        tp_size: 4,
        max_context: 262_144,
        max_concurrency: 8,
        kv_codec: KvCodecKind::Tq4Nc,
        mtp_steps: 7,
        ..EngineConfig::default()
    };
    let plan_nccl = SM70ExecutionPlan::resolve_with_comm(
        &cfg_nccl,
        &hw_nv,
        &model,
        true,
        crate::CommBackendMode::Nccl,
    )
    .unwrap();
    assert!(!plan_nccl.prefill_lane.enabled);
    assert_eq!(plan_nccl.vram.kv_block_bytes, 37_632);
    assert!(plan_nccl.vram.num_kv_blocks > 100_000);

    // 4. Legacy DFlash2 pack without sliding window (`meta[10] == 0`) retains full-context INT8:
    //    main TQ4-NC (25,344 B) + QSA idx (12,288 B) + DFlash2 INT8 (42,240 B) = 79,872 B.
    let mut no_win_bytes = meta_bytes.clone();
    no_win_bytes[40..44].copy_from_slice(&0i32.to_le_bytes());
    let buf_len = buf.len();
    buf[buf_len - 44..].copy_from_slice(&no_win_bytes);
    fs::write(tmp.join("rank0.1cw"), buf).unwrap();
    let plan_full = SM70ExecutionPlan::resolve(&cfg_nv_c32, &hw_nv, &model).unwrap();
    assert!(plan_full.prefill_lane.enabled);
    assert_eq!(plan_full.vram.kv_block_bytes, 79_872);
    assert!(plan_nv_c32.vram.num_kv_blocks > plan_full.vram.num_kv_blocks);
    let _ = fs::remove_dir_all(&tmp);
}
