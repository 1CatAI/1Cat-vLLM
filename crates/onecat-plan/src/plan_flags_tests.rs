// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Planner tests for `--kv-codec` / `--hicache-gb` on a fixed-layout family.

use onecat_ops::DeviceInfo;
use serde_json::json;

use super::SM70ExecutionPlan;
use crate::{EngineConfig, KvCodecKind, ModelConfig};

const GIB: u64 = 1024 * 1024 * 1024;

fn full_mesh_v100s(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    (0..n as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * GIB,
            free_vram_bytes: 31 * GIB,
            nvlink_peers_mask: all_bits & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".to_string(),
        })
        .collect()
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

fn qwen4_moe_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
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
    .unwrap()
}

fn qwen25_fp16_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": 152064,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": false
    }))
    .unwrap()
}

fn dsv41_plan(cfg: &EngineConfig) -> anyhow::Result<SM70ExecutionPlan> {
    SM70ExecutionPlan::resolve(cfg, &full_mesh_v100s(4), &deepseek_v41_cfg())
}

fn dsv41_pp4_tp4_cfg() -> EngineConfig {
    EngineConfig {
        tp_size: 4,
        pp_size: 4,
        ..EngineConfig::default()
    }
}

#[test]
fn dsv41_reports_the_fixed_int8_kv_codec_and_rejects_other_codecs() {
    // The CLI default `fp16` is a no-op here: the plan reports the INT8 layout the rank stores.
    let default_plan = dsv41_plan(&dsv41_pp4_tp4_cfg()).unwrap();
    assert_eq!(default_plan.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(default_plan.kernels.kv_codec, "int8_per_token_head");
    assert_eq!(
        default_plan.kernels.attention,
        "flash_v100_mla_dcp_int8_sm70"
    );
    let manifest = default_plan.manifest_string();
    let kv_line = manifest
        .lines()
        .find(|l| l.contains("[7] KV Codec"))
        .expect("[7] KV Codec line must be present");
    assert!(
        kv_line.contains("[7] KV Codec   : int8_per_token_head"),
        "got: {kv_line}"
    );
    let plan_json = serde_json::to_value(&default_plan).unwrap();
    assert_eq!(plan_json["kv_codec"], "int8_per_token_head");

    // `--kv-codec int8` matches the fixed layout, so it changes nothing.
    let int8_plan = dsv41_plan(&EngineConfig {
        kv_codec: KvCodecKind::Int8PerTokenHead,
        ..dsv41_pp4_tp4_cfg()
    })
    .unwrap();
    assert_eq!(int8_plan.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(
        int8_plan.vram.num_kv_blocks,
        default_plan.vram.num_kv_blocks
    );

    // Any other codec used to be accepted and silently ignored.
    for codec in [KvCodecKind::Fp8E4m3, KvCodecKind::Nvfp4Planar] {
        let err = dsv41_plan(&EngineConfig {
            kv_codec: codec,
            ..dsv41_pp4_tp4_cfg()
        })
        .expect_err("a codec the family cannot store must be rejected");
        assert!(
            err.to_string().contains(&format!(
                "deepseek_v41 stores a fixed int8_per_token_head KV cache, so it does not support --kv-codec {}",
                codec.as_str()
            )),
            "got: {err:#}"
        );
    }

    // A family with a selectable codec keeps echoing the request.
    let q4_int8 = SM70ExecutionPlan::resolve(
        &EngineConfig {
            tp_size: 4,
            kv_codec: KvCodecKind::Int8PerTokenHead,
            ..EngineConfig::default()
        },
        &full_mesh_v100s(4),
        &qwen4_moe_cfg(),
    )
    .unwrap();
    assert_eq!(q4_int8.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(q4_int8.kernels.kv_codec, "int8_per_token_head");
}

#[test]
fn dsv41_drops_the_hicache_budget_and_reports_zero() {
    let plain = dsv41_plan(&dsv41_pp4_tp4_cfg()).unwrap();
    let with_hicache = dsv41_plan(&EngineConfig {
        hicache_cpu_gb: 64.0,
        ..dsv41_pp4_tp4_cfg()
    })
    .unwrap();

    // The family has no host KV offload path, so rank init never allocates an L2 slab.
    assert_eq!(with_hicache.hicache_cpu_gb, 0.0);
    assert_eq!(with_hicache.vram.num_kv_blocks, plain.vram.num_kv_blocks);
    assert_eq!(with_hicache.vram.kv_cache_bytes, plain.vram.kv_cache_bytes);
    assert_eq!(
        with_hicache.vram.activation_workspace_bytes,
        plain.vram.activation_workspace_bytes
    );
    assert_eq!(
        with_hicache.vram.gdn_state_bytes,
        plain.vram.gdn_state_bytes
    );
    assert_eq!(
        serde_json::to_value(&with_hicache).unwrap()["hicache_cpu_gb"],
        0.0
    );

    // A family with a host offload path keeps the requested budget untouched.
    let q4_hicache = SM70ExecutionPlan::resolve(
        &EngineConfig {
            tp_size: 4,
            hicache_cpu_gb: 64.0,
            ..EngineConfig::default()
        },
        &full_mesh_v100s(4),
        &qwen4_moe_cfg(),
    )
    .unwrap();
    assert_eq!(q4_hicache.hicache_cpu_gb, 64.0);
}

#[test]
fn max_context_error_only_suggests_a_kv_codec_switch_while_fp16() {
    // A fixed INT8 family cannot gain capacity from `--kv-codec int8`.
    let err = dsv41_plan(&EngineConfig {
        max_context: 100_000_000,
        strict_plan: true,
        ..dsv41_pp4_tp4_cfg()
    })
    .expect_err("an impossible max_context must be rejected")
    .to_string();
    assert!(
        err.contains("requested max_context=100000000"),
        "got: {err}"
    );
    assert!(!err.contains("switch --kv-codec int8"), "got: {err}");

    // An FP16 family still gets the hint, and it is real advice: the same request fits once INT8.
    let hw2 = full_mesh_v100s(2);
    let million = EngineConfig {
        tp_size: 2,
        max_context: 1_048_576,
        strict_plan: true,
        ..EngineConfig::default()
    };
    let fp16_err = SM70ExecutionPlan::resolve(&million, &hw2, &qwen25_fp16_cfg())
        .expect_err("a 1M FP16 context must exceed the hard ceiling")
        .to_string();
    assert!(
        fp16_err.contains("requested max_context=1048576"),
        "got: {fp16_err}"
    );
    assert!(
        fp16_err.contains("switch --kv-codec int8"),
        "got: {fp16_err}"
    );
    assert!(
        SM70ExecutionPlan::resolve(
            &EngineConfig {
                kv_codec: KvCodecKind::Int8PerTokenHead,
                ..million
            },
            &hw2,
            &qwen25_fp16_cfg(),
        )
        .is_ok()
    );

    // A family that already stores INT8 cannot gain from the hint, so it is left out.
    let impossible = EngineConfig {
        tp_size: 2,
        max_context: 100_000_000,
        strict_plan: true,
        ..EngineConfig::default()
    };
    let int8_err = SM70ExecutionPlan::resolve(
        &EngineConfig {
            kv_codec: KvCodecKind::Int8PerTokenHead,
            ..impossible
        },
        &hw2,
        &qwen25_fp16_cfg(),
    )
    .expect_err("an impossible max_context must be rejected")
    .to_string();
    assert!(
        int8_err.contains("requested max_context=100000000"),
        "got: {int8_err}"
    );
    assert!(
        !int8_err.contains("switch --kv-codec int8"),
        "got: {int8_err}"
    );
}

#[test]
fn muse_glimmer_plan_resolves_nvfp4_and_bf16_defaults() {
    use crate::{CommAccelPolicy, ModelFamily, QuantScheme, SpecAccelPolicy};

    let hw4 = full_mesh_v100s(4);
    let mut nvfp4 = ModelConfig::from_json_value(&json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "quantization_config": {"quant_algo": "MIXED_PRECISION", "producer": "modelopt",
            "quantized_layers": {"model.layers.0.self_attn.q_proj": {"quant_algo": "W4A16_NVFP4"}}},
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": 202048,
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 52,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 128
        }
    }))
    .unwrap();
    assert_eq!(nvfp4.family, ModelFamily::MuseGlimmer);
    assert_eq!(nvfp4.quant_scheme, QuantScheme::Nvfp4);
    assert_eq!(
        (nvfp4.unpadded_vocab_size, nvfp4.vocab_size),
        (202048, 202240)
    );
    assert!(nvfp4.attn_output_gate && nvfp4.gemma_rms_norm);
    assert_eq!(crate::capacity::extra_mtp_kv_layers(&nvfp4, 7, 4, None), 10);
    assert_eq!(crate::capacity::extra_mtp_kv_layers(&nvfp4, 0, 4, None), 0);

    nvfp4.has_dflash2 = true;
    let cfg = EngineConfig {
        tp_size: 4,
        mtp_steps: 7,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw4, &nvfp4).unwrap();
    assert_eq!(plan.dcp_size, 1);
    assert_eq!(plan.accel.comm.policy, CommAccelPolicy::DirectPushArRmsNorm);
    assert_eq!(plan.accel.spec.policy, SpecAccelPolicy::DFlash2Parallel);
    assert_eq!(plan.mtp_steps, 7);

    let bad_kv = EngineConfig {
        kv_codec: KvCodecKind::Tq4Nc,
        ..cfg.clone()
    };
    assert!(SM70ExecutionPlan::resolve(&bad_kv, &hw4, &nvfp4).is_err());

    let bf16 = ModelConfig::from_json_value(&json!({
        "architectures": ["MuseGlimmerForCausalLM"],
        "model_type": "muse_glimmer",
        "vocab_size": 202048,
        "hidden_size": 6656,
        "intermediate_size": 19968,
        "num_hidden_layers": 52,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 128
    }))
    .unwrap();
    assert_eq!(bf16.quant_scheme, QuantScheme::Fp16);
    let plan_bf16 = SM70ExecutionPlan::resolve(&cfg, &hw4, &bf16).unwrap();
    assert_eq!(
        plan_bf16.accel.comm.policy,
        CommAccelPolicy::DirectPushArRmsNorm
    );
    assert_eq!(plan_bf16.accel.spec.policy, SpecAccelPolicy::None);
    assert_eq!(plan_bf16.dcp_size, 1);
}
