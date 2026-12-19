// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Planner tests of the short-prompt chunk cap: it is checked against the chunk the
// planner resolves, which can be lower than the requested one.

use onecat_ops::DeviceInfo;
use serde_json::json;

use super::SM70ExecutionPlan;
use crate::{EngineConfig, ModelConfig, SchedulerPolicyConfig, ShortPromptChunking};

const GIB: u64 = 1024 * 1024 * 1024;

/// Two 16 GiB V100s: the 27B NVFP4 setup of `tp2_27b_prefill_chunk_keeps_4096_on_32gb_and_steps_down_without_oom_on_16gb`,
/// where a requested chunk of 4096 resolves to 2048.
fn two_16gb_v100s() -> Vec<DeviceInfo> {
    (0..2)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 16 * GIB,
            free_vram_bytes: 15 * GIB + 512 * 1024 * 1024,
            nvlink_peers_mask: 0b11 & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-16GB".to_string(),
        })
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

fn config() -> EngineConfig {
    EngineConfig {
        tp_size: 2,
        max_concurrency: 16,
        max_context: 0,
        prefill_chunk: 4096,
        gpu_memory_util: 0.90,
        mtp_steps: 4,
        ..EngineConfig::default()
    }
}

fn policy(chunk_tokens: Option<usize>) -> SchedulerPolicyConfig {
    SchedulerPolicyConfig {
        short_prompt_chunking: ShortPromptChunking::from_flags(
            chunk_tokens,
            chunk_tokens.map(|_| 12288),
        )
        .unwrap(),
        ..SchedulerPolicyConfig::default()
    }
}

fn resolve(chunk_tokens: Option<usize>) -> anyhow::Result<SM70ExecutionPlan> {
    SM70ExecutionPlan::resolve_with_scheduler_config(
        &config(),
        &two_16gb_v100s(),
        &qwen35_dense_cfg(),
        false,
        policy(chunk_tokens),
    )
}

#[test]
fn the_plan_carries_a_short_chunk_that_fits_the_resolved_chunk() {
    let plan = resolve(Some(512)).unwrap();
    assert_eq!(plan.prefill_chunk, 2048);
    assert_eq!(plan.scheduler, policy(Some(512)));
    assert!(plan.manifest_string().contains("short_prompt_chunk=512"));
}

#[test]
fn a_short_chunk_above_the_resolved_chunk_fails_the_plan() {
    // 3000 is below the requested 4096, but the planner steps the chunk down to 2048.
    let err = resolve(Some(3000)).unwrap_err().to_string();
    assert!(err.contains("exceeds the prefill chunk 2048"), "{err}");
}

#[test]
fn without_the_setting_the_plan_names_none() {
    let plan = resolve(None).unwrap();
    assert_eq!(plan.scheduler.short_prompt_chunking, None);
    assert!(plan.manifest_string().contains("short_prompt_chunk=off"));
}
