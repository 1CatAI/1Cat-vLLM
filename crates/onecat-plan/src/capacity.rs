// SPDX-License-Identifier: Apache-2.0
//! Planning estimates, resident rank budgets and final usable pages are separate quantities.

use std::fmt;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::config::KvCodecKind;
use crate::{EngineConfig, ModelConfig, ModelFamily, SM70ExecutionPlan};

/// Pre-load KV context bounds distinguishing the conservative pre-load estimate from the
/// provable hard upper bound that post-load `reconcile_context` can never exceed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextCapacityBounds {
    /// Conservative pre-load KV token capacity estimate (`plan.vram.kv_capacity_tokens`).
    pub conservative_est_tokens: usize,
    /// Provable pre-load upper bound on resident post-load usable KV tokens for this model family.
    pub hard_max_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VramBudget {
    pub total_vram_bytes: u64,
    pub usable_vram_bytes: u64,
    pub estimated_weights_bytes: u64,
    pub activation_workspace_bytes: u64,
    pub gdn_state_bytes: u64,
    pub kv_cache_bytes: u64,
    pub kv_block_bytes: u64,
    pub num_kv_blocks: usize,
    pub kv_capacity_tokens: usize,
}

/// Additional target-equivalent KV layers reserved for speculative drafter KV caches.
pub(crate) fn extra_mtp_kv_layers(
    model_cfg: &ModelConfig,
    mtp_steps: usize,
    tp_size: usize,
    df_kv_geom: Option<(usize, usize, usize)>,
) -> u64 {
    if mtp_steps == 0 {
        return 0;
    }
    match model_cfg.family {
        ModelFamily::Inkling2 => model_cfg.mtp_num_hidden_layers.max(1) as u64,
        ModelFamily::MuseGlimmer => {
            let tp = tp_size.max(1);
            let target_kvh = (model_cfg.num_key_value_heads / tp).max(1);
            let (df_l, df_kvh) = df_kv_geom.map_or((5, 8), |(l, kvh, _)| (l, kvh));
            let df_local = (df_kvh / tp).max(1);
            (df_l * df_local).div_ceil(target_kvh) as u64
        }
        _ => 1,
    }
}

impl VramBudget {
    /// After loading the arena, count its bytes exactly once. Keep the pre-load limit even
    /// if other processes released memory, and never spend bytes a concurrent user took.
    pub fn for_loaded_rank(&self, arena: u64, free_after_load: u64, block_size: usize) -> Self {
        let usable = self
            .usable_vram_bytes
            .min(free_after_load.saturating_add(arena));
        let weights = arena.max(self.estimated_weights_bytes);
        let available = usable
            .saturating_sub(weights)
            .saturating_sub(self.activation_workspace_bytes)
            .saturating_sub(self.gdn_state_bytes);
        let bytes = available.min(self.kv_cache_bytes);
        let blocks = bytes.checked_div(self.kv_block_bytes).unwrap_or(0) as usize;
        Self {
            usable_vram_bytes: usable,
            estimated_weights_bytes: weights,
            kv_cache_bytes: blocks as u64 * self.kv_block_bytes,
            num_kv_blocks: blocks,
            kv_capacity_tokens: blocks.saturating_sub(1).saturating_mul(block_size),
            ..self.clone()
        }
    }

    /// Scratch or a sidecar must never turn an exhausted budget into a minimum-sized allocation.
    pub fn require_blocks(blocks: usize, minimum: usize) -> Result<usize> {
        if blocks < minimum {
            bail!(
                "insufficient VRAM after rank weights, state and workspace: {blocks} KV blocks available, need at least {minimum} including graph padding. Reduce concurrency, prefill chunk or draft width"
            );
        }
        Ok(blocks)
    }

    /// Computes both the conservative pre-load KV token estimate and the provable hard upper bound
    /// on post-load usable KV tokens across all supported model families:
    /// - `Qwen35Dense` / `Inkling2`: rank init caps KV bytes by `self.kv_cache_bytes` via
    ///   `for_loaded_rank` and excludes 1 graph-padding block, so `self.kv_capacity_tokens` is exact.
    /// - `DeepseekV41`: sizes INT8+DCP compressed KV directly to post-load free VRAM up to the
    ///   2,250,000-block virtual MLA arena ceiling (`init.rs`); `hard_max` is bounded by fitting
    ///   KV pages within `usable_vram_bytes` capped at 2,250,000 virtual blocks.
    /// - `Qwen4Moe`: rank init computes exact post-load KV blocks after optional PLE host eviction
    ///   without capping at `self.num_kv_blocks`; its hard ceiling is bounded by fitting full-attn
    ///   KV pages alone within `usable_vram_bytes` (never rejecting a runnable boundary).
    /// - `Gemma4`: rank init caps KV bytes by `self.kv_cache_bytes`, while YOCO KV sharing can
    ///   reduce active KV layers below `num_kv_layers`; its hard ceiling uses a 1-layer minimum.
    pub fn context_capacity_bounds(
        &self,
        config: &EngineConfig,
        model_cfg: &ModelConfig,
        dcp_size: usize,
    ) -> ContextCapacityBounds {
        let conservative = self.kv_capacity_tokens;
        let block_size = config.block_size.max(1);
        let max_indexable = (i32::MAX as usize) / block_size - 1;
        let hard_max = match model_cfg.family {
            ModelFamily::Qwen35Dense | ModelFamily::Inkling2 | ModelFamily::MuseGlimmer => {
                conservative
            }
            ModelFamily::DeepseekV41 => {
                let arena_cap = 2_250_000usize.saturating_mul(block_size);
                let phys_blocks = (self.usable_vram_bytes / self.kv_block_bytes.max(1)) as usize;
                let phys_cap = phys_blocks
                    .min(2_250_000)
                    .min(max_indexable)
                    .saturating_sub(1)
                    .saturating_mul(block_size);
                conservative.min(arena_cap).max(phys_cap)
            }
            ModelFamily::Qwen4Moe | ModelFamily::Mistral5 => {
                let local_full_layers = model_cfg
                    .num_kv_layers()
                    .div_ceil(config.pp_size.max(1))
                    .max(1) as u64;
                let local_kv_heads = (model_cfg.num_key_value_heads / config.tp_size).max(1) as u64;
                let blk = block_size as u64;
                let kv_bpe_x2 = config.kv_codec.bytes_per_elem_x2() as u64;
                let data_per_kv =
                    (blk * local_kv_heads * (model_cfg.head_dim as u64) * kv_bpe_x2) / 2;
                let scale_per_kv = if config.kv_codec.has_scales() {
                    blk * local_kv_heads * 4
                } else {
                    0
                };
                let min_block_bytes = ((local_full_layers * 2 * (data_per_kv + scale_per_kv))
                    / (dcp_size.max(1) as u64))
                    .max(1);
                let phys_blocks = (self.usable_vram_bytes / min_block_bytes) as usize;
                phys_blocks
                    .min(max_indexable)
                    .saturating_sub(1)
                    .saturating_mul(block_size)
                    .max(conservative)
            }
            ModelFamily::Gemma4 => {
                let local_kv_heads = (model_cfg.num_key_value_heads / config.tp_size).max(1) as u64;
                let blk = block_size as u64;
                let kv_bpe_x2 = config.kv_codec.bytes_per_elem_x2() as u64;
                let data_per_kv =
                    (blk * local_kv_heads * (model_cfg.head_dim as u64) * kv_bpe_x2) / 2;
                let scale_per_kv = if config.kv_codec.has_scales() {
                    blk * local_kv_heads * 4
                } else {
                    0
                };
                let min_layer_blk = (2 * (data_per_kv + scale_per_kv)).max(1);
                let max_blocks = (self.kv_cache_bytes / min_layer_blk) as usize;
                max_blocks
                    .min(max_indexable)
                    .saturating_sub(1)
                    .saturating_mul(block_size)
                    .max(conservative)
            }
        };
        ContextCapacityBounds {
            conservative_est_tokens: conservative,
            hard_max_tokens: hard_max,
        }
    }

    /// Enforces pre-load `--max-context` feasibility shared by `onecat plan`, `serve`, and `bench`.
    ///
    /// - Rejects only provably impossible requests (`max_context > hard_max_tokens`) under
    ///   `strict_plan=true`, preserving runnable boundaries and `--no-strict` clamping semantics.
    /// - Emits a warning (without failing) when `max_context` exceeds the conservative pre-load
    ///   estimate (`conservative_est_tokens`) while remaining within `hard_max_tokens`.
    pub fn validate_requested_max_context(
        &self,
        config: &EngineConfig,
        model_cfg: &ModelConfig,
        dcp_size: usize,
    ) -> Result<()> {
        if config.max_context == 0 {
            return Ok(());
        }
        let bounds = self.context_capacity_bounds(config, model_cfg, dcp_size);
        if config.max_context > bounds.hard_max_tokens {
            let est_blocks = self.num_kv_blocks.saturating_sub(1);
            // Switching to INT8 only buys capacity for a family that currently stores FP16.
            let kv_hint = if config.kv_codec == KvCodecKind::Fp16 {
                ", switch --kv-codec int8"
            } else {
                ""
            };
            let msg = format!(
                "requested max_context={} exceeds maximum possible GPU KV capacity of {} tokens \
                 (pre-load hard ceiling; conservative pre-load estimate: {} tokens, {est_blocks} blocks x {} tokens; \
                 actual resident capacity is still verified after weight load). \
                 Lower --max-context to <= {}, omit --max-context for auto, reduce --max-concurrency, \
                 increase --tp{kv_hint}, or pass --no-strict to clamp after load",
                config.max_context,
                bounds.hard_max_tokens,
                bounds.conservative_est_tokens,
                config.block_size,
                bounds.hard_max_tokens,
            );
            if config.strict_plan {
                bail!("{msg}");
            }
            warn!(
                "{msg} [strict_plan=false; runtime will clamp to actual resident GPU KV capacity]"
            );
        } else if config.max_context > bounds.conservative_est_tokens {
            warn!(
                requested_max_context = config.max_context,
                conservative_est_tokens = bounds.conservative_est_tokens,
                hard_max_tokens = bounds.hard_max_tokens,
                "requested --max-context exceeds conservative pre-load KV estimate; \
                 startup will enforce exact post-load resident GPU KV capacity"
            );
        }
        Ok(())
    }
}

impl SM70ExecutionPlan {
    /// Called only after every participating rank has reported its usable (non-padding) pages.
    pub fn reconcile_context(&mut self, config: &EngineConfig, usable_blocks: usize) -> Result<()> {
        let capacity = usable_blocks.saturating_mul(self.block_size);
        if capacity == 0 || (config.strict_plan && config.max_context > capacity) {
            bail!(
                "requested max_context={} exceeds usable GPU KV capacity of {capacity} tokens ({usable_blocks} blocks x {} tokens on the limiting rank). Lower --max-context, use auto or reduce concurrency",
                config.max_context,
                self.block_size
            );
        }
        if self.max_context > capacity {
            warn!(
                planned = self.max_context,
                capacity, usable_blocks, "limiting context to actual GPU KV capacity"
            );
            self.max_context = capacity;
        }
        Ok(())
    }

    /// Crisp 11-line deterministic execution plan manifest + audited Acceleration Matrix.
    pub fn manifest_string(&self) -> String {
        let gib = 1024.0 * 1024.0 * 1024.0;
        let buckets_str = if self.graph_buckets.is_empty() {
            "disabled".to_string()
        } else {
            self.graph_buckets
                .iter()
                .map(|b| b.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        let spec_str = if self.accel.spec.active && self.accel.spec_draft_steps > 0 {
            let k = self.mtp_steps.max(self.accel.spec_draft_steps);
            let method = self
                .accel
                .spec
                .policy
                .method()
                .unwrap_or(self.accel.spec.policy.as_str());
            let mode = if self.spec_dynamic && k > 1 {
                "dynamic"
            } else {
                "fixed"
            };
            format!("{method} (k={k}, {mode})")
        } else {
            "off".to_string()
        };
        let short_prompt_str = self.scheduler.short_prompt_chunking.map_or_else(
            || "off".to_string(),
            |short| {
                format!(
                    "{} (prompts <= {} tokens)",
                    short.chunk_tokens, short.threshold_tokens
                )
            },
        );
        let dcp_str = if self.dcp_size > 1 {
            format!(" DCP={}", self.dcp_size)
        } else {
            String::new()
        };
        let (v, k) = (&self.vram, &self.kernels);
        let (kv_gib, tot_gib, use_gib, w_gib, sc_gib, gdn_gib) = (
            v.kv_cache_bytes as f64 / gib,
            v.total_vram_bytes as f64 / gib,
            v.usable_vram_bytes as f64 / gib,
            v.estimated_weights_bytes as f64 / gib,
            v.activation_workspace_bytes as f64 / gib,
            v.gdn_state_bytes as f64 / gib,
        );
        let ver = env!("CARGO_PKG_VERSION");
        format!(
            "=== 1Cat-vLLM {ver} SM70 Execution Plan ===\n\
             [1] Model      : {} ({}, quant={})\n\
             [2] Hardware   : {}x {} ({}, min_sm_clk={} MHz, nvlink_mesh={})\n\
             [3] Parallel   : TP={} PP={}{dcp_str} devices={:?}\n\
             [4] GEMM       : {}\n\
             [5] Attention  : {} | SSM: {}\n\
             [6] MoE        : {} | Comm: {}\n\
             [7] KV Codec   : {} (block={}, pre-load est {} blocks = {} tokens, {kv_gib:.2} GiB)\n\
             [8] VRAM/Rank  : total={tot_gib:.2} GiB usable={use_gib:.2} GiB weights~={w_gib:.2} GiB scratch={sc_gib:.2} GiB gdn={gdn_gib:.2} GiB\n\
             [9] Runtime    : max_ctx={} max_conc={} prefill_chunk={} short_prompt_chunk={short_prompt_str} prefix_cache={}\n\
             [10] Graphs    : buckets=[{buckets_str}] | Spec: {spec_str} | Sampler: {}\n\
             [11] Mini-PD   : {}\n\
             {}",
            self.architecture,
            self.model_family.as_str(),
            self.quant_scheme.as_str(),
            self.devices.len(),
            self.gpu_name,
            self.sm_version,
            self.min_observed_sm_clock_mhz,
            self.nvlink_full_mesh,
            self.tp_size,
            self.pp_size,
            self.devices,
            k.gemm,
            k.attention,
            k.ssm,
            k.moe,
            k.comm,
            k.kv_codec,
            self.block_size,
            v.num_kv_blocks,
            v.kv_capacity_tokens,
            self.max_context,
            self.max_concurrency,
            self.prefill_chunk,
            self.enable_prefix_cache,
            k.sampler,
            self.prefill_lane.summary_line(),
            self.accel.format_matrix(),
        )
    }

    /// Formats the execution plan summary including the full SM70 Acceleration Matrix.
    pub fn format_summary(&self) -> String {
        self.manifest_string()
    }

    pub fn format_10_line_summary(&self) -> String {
        self.manifest_string()
    }

    pub fn print_manifest(&self) {
        println!("{}", self.manifest_string());
    }
}

impl fmt::Display for SM70ExecutionPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.manifest_string())
    }
}

#[cfg(test)]
mod tests {
    use onecat_ops::DeviceInfo;
    use serde_json::json;

    use super::*;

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

    fn qwen25_7b_fp16_cfg() -> ModelConfig {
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

    #[test]
    fn rsi0093_dense_max_context_rejects_impossible_preserves_boundary_and_no_strict() {
        let hw2 = full_mesh_v100s(2);
        let model = qwen25_7b_fp16_cfg();

        // 1. Auto context succeeds.
        let base_cfg = EngineConfig {
            tp_size: 2,
            max_context: 0,
            max_concurrency: 64,
            ..EngineConfig::default()
        };
        let auto_plan = SM70ExecutionPlan::resolve(&base_cfg, &hw2, &model).unwrap();
        assert_eq!(auto_plan.max_context, 32_768);

        // 2. Provably impossible 1M context rejected under strict_plan=true.
        let too_big_cfg = EngineConfig {
            max_context: 1_048_576,
            strict_plan: true,
            ..base_cfg.clone()
        };
        let err = SM70ExecutionPlan::resolve(&too_big_cfg, &hw2, &model)
            .unwrap_err()
            .to_string();
        assert!(err.contains("requested max_context=1048576"));
        assert!(err.contains("pre-load hard ceiling"));
        assert!(err.contains("--no-strict"));

        // 3. Same 1M context succeeds with warning under --no-strict (`strict_plan=false`),
        //    and post-load reconcile_context clamps cleanly.
        let no_strict_cfg = EngineConfig {
            strict_plan: false,
            ..too_big_cfg
        };
        let mut relaxed = SM70ExecutionPlan::resolve(&no_strict_cfg, &hw2, &model).unwrap();
        let cap = relaxed.vram.kv_capacity_tokens;
        assert!(cap < 1_048_576);
        relaxed
            .reconcile_context(&no_strict_cfg, cap / relaxed.block_size)
            .unwrap();
        assert_eq!(relaxed.max_context, cap);

        // 4. Exact runnable ceiling succeeds in plan, while +1 token over ceiling is rejected.
        let boundary_cfg = EngineConfig {
            max_context: cap,
            strict_plan: true,
            ..base_cfg.clone()
        };
        let mut boundary_plan = SM70ExecutionPlan::resolve(&boundary_cfg, &hw2, &model).unwrap();
        assert_eq!(boundary_plan.max_context, cap);
        // Pre-load estimate is never a guarantee: fewer post-load blocks still fail reconcile.
        assert!(
            boundary_plan
                .reconcile_context(&boundary_cfg, (cap / boundary_plan.block_size) - 1)
                .is_err()
        );

        let over_by_one_cfg = EngineConfig {
            max_context: cap + 1,
            strict_plan: true,
            ..base_cfg
        };
        assert!(SM70ExecutionPlan::resolve(&over_by_one_cfg, &hw2, &model).is_err());
    }

    #[test]
    fn rsi0093_qwen4_moe_separates_conservative_estimate_from_physical_ceiling() {
        let hw4 = full_mesh_v100s(4);
        let model = qwen4_moe_cfg();
        let base_cfg = EngineConfig {
            tp_size: 4,
            max_context: 0,
            max_concurrency: 64,
            ..EngineConfig::default()
        };
        let plan = SM70ExecutionPlan::resolve(&base_cfg, &hw4, &model).unwrap();
        let bounds = plan
            .vram
            .context_capacity_bounds(&base_cfg, &model, plan.dcp_size);
        assert!(
            bounds.hard_max_tokens > bounds.conservative_est_tokens,
            "Qwen4Moe must separate conservative estimate ({}) from physical ceiling ({})",
            bounds.conservative_est_tokens,
            bounds.hard_max_tokens
        );

        // Above conservative estimate but below physical ceiling -> allowed (with warning),
        // preserving runnable boundaries when post-load PLE eviction frees extra KV VRAM.
        let mid_ctx = bounds.conservative_est_tokens + 16_384;
        assert!(mid_ctx <= bounds.hard_max_tokens);
        let mid_cfg = EngineConfig {
            max_context: mid_ctx,
            strict_plan: true,
            ..base_cfg.clone()
        };
        assert!(SM70ExecutionPlan::resolve(&mid_cfg, &hw4, &model).is_ok());

        // Above physical ceiling (impossible even at zero weights) -> rejected under strict.
        let impossible_cfg = EngineConfig {
            max_context: bounds.hard_max_tokens + 16,
            strict_plan: true,
            ..base_cfg
        };
        assert!(SM70ExecutionPlan::resolve(&impossible_cfg, &hw4, &model).is_err());
        let impossible_relaxed = EngineConfig {
            strict_plan: false,
            ..impossible_cfg
        };
        assert!(SM70ExecutionPlan::resolve(&impossible_relaxed, &hw4, &model).is_ok());
    }

    #[test]
    fn deepseek_v41_pp4_tp4_allows_1m_context_and_rejects_impossible_ceiling() {
        let hw4 = full_mesh_v100s(4);
        let model = ModelConfig::from_json_value(&json!({
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "vocab_size": 129280,
            "hidden_size": 5120,
            "intermediate_size": 12288,
            "num_hidden_layers": 40,
            "num_attention_heads": 64,
            "num_key_value_heads": 64,
            "head_dim": 128,
            "num_experts": 128,
            "num_experts_per_tok": 6,
            "moe_intermediate_size": 1536,
            "shared_expert_intermediate_size": 3072,
            "max_position_embeddings": 1048576
        }))
        .unwrap();
        let cfg_1m = EngineConfig {
            tp_size: 4,
            pp_size: 4,
            max_context: 1_048_576,
            max_concurrency: 32,
            strict_plan: true,
            ..EngineConfig::default()
        };
        let plan = SM70ExecutionPlan::resolve(&cfg_1m, &hw4, &model).unwrap();
        assert_eq!(plan.max_context, 1_048_576);

        let cfg_impossible = EngineConfig {
            max_context: 100_000_000,
            ..cfg_1m
        };
        assert!(SM70ExecutionPlan::resolve(&cfg_impossible, &hw4, &model).is_err());
    }
}
