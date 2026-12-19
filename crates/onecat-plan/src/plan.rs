// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure deterministic SM70ExecutionPlan resolver.

use anyhow::{Result, bail};
use onecat_ops::DeviceInfo;
use serde::{Deserialize, Serialize};
use tracing::warn;

use crate::accel::{
    AccelerationProfile, AccelerationRegistry, SpecAccelPolicy, spec_dynamic_active,
};
use crate::config::{EngineConfig, KvCodecKind};
use crate::lane::PrefillLanePlan;
use crate::model_config::{ModelConfig, ModelFamily, QuantScheme};
use crate::scheduler_config::SchedulerPolicyConfig;
use crate::vram_budget::{format_tight_capacity_warning, resolve_budget_and_concurrency};

pub const DEFAULT_GRAPH_BUCKETS: [usize; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

pub use crate::capacity::{ContextCapacityBounds, VramBudget};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelSelection {
    pub gemm: String,
    pub attention: String,
    pub moe: String,
    pub ssm: String,
    pub kv_codec: String,
    pub comm: String,
    pub sampler: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SM70ExecutionPlan {
    pub model_family: ModelFamily,
    pub architecture: String,
    pub quant_scheme: QuantScheme,
    pub tp_size: usize,
    pub pp_size: usize,
    pub dcp_size: usize,
    pub devices: Vec<i32>,
    pub gpu_name: String,
    pub sm_version: String,
    pub min_observed_sm_clock_mhz: i32,
    pub nvlink_full_mesh: bool,
    pub kv_codec: KvCodecKind,
    pub block_size: usize,
    pub max_context: usize,
    pub max_concurrency: usize,
    pub prefill_chunk: usize,
    pub enable_cudagraph: bool,
    pub enable_prefix_cache: bool,
    pub hicache_cpu_gb: f32,
    pub spec_dynamic: bool,
    pub mtp_steps: usize,
    pub graph_buckets: Vec<usize>,
    pub kernels: KernelSelection,
    pub vram: VramBudget,
    pub accel: AccelerationProfile,
    pub prefill_lane: PrefillLanePlan,
    #[serde(default)]
    pub scheduler: SchedulerPolicyConfig,
}

impl SM70ExecutionPlan {
    /// Resolves default Decode Context Parallelism (`dcp_size`) for MoE/MLA models whose
    /// `num_key_value_heads < tp_size` (e.g. Qwen4-35B with 2 KV heads on TP=4 -> `dcp_size = 2`;
    /// DeepSeek-V4.1 MLA or Mistral 5 MQA-1 on TP=4 -> `dcp_size = 4`).
    pub fn resolve_default_dcp_size(model_cfg: &ModelConfig, tp_size: usize) -> usize {
        if model_cfg.family == ModelFamily::DeepseekV41
            && tp_size > 1
            && tp_size.is_power_of_two()
            && tp_size <= 8
        {
            return tp_size;
        }
        if model_cfg.family == ModelFamily::Mistral5
            && model_cfg.num_key_value_heads == 1
            && tp_size > 1
            && tp_size.is_power_of_two()
            && tp_size <= 8
        {
            return tp_size;
        }
        if matches!(
            model_cfg.family,
            ModelFamily::Qwen4Moe | ModelFamily::Mistral5
        ) && model_cfg.num_experts > 0
            && model_cfg.num_key_value_heads > 0
            && model_cfg.num_key_value_heads < tp_size
            && tp_size.is_multiple_of(model_cfg.num_key_value_heads)
        {
            let ratio = tp_size / model_cfg.num_key_value_heads;
            if ratio.is_power_of_two() && ratio <= 8 {
                return ratio;
            }
        }
        1
    }

    /// Returns this rank's DCP shard index (`rank % dcp_size`, or `0` when DCP is disabled).
    #[inline]
    pub fn dcp_rank(&self, rank: usize) -> usize {
        if self.dcp_size > 1 {
            rank % self.dcp_size
        } else {
            0
        }
    }

    /// Pure deterministic planner: resolves exact SM70 kernels and VRAM budgets from
    /// strongly-typed config, probed GPU info, and model config.
    ///
    /// Keeps Decode Context Parallelism (`dcp_size > 1`) enabled by default for MoE models
    /// whose `num_key_value_heads < tp_size` (e.g., Qwen4-35B / Qwen3.5-35B-MoE with 2 KV heads
    /// on TP=4 -> `DCP=2`): on 4×32GB V100 at C=32, `DCP=2` boosts KV/prefix-cache capacity by
    /// +61% (1.48M–1.71M tokens vs 916K < 1M unsharded) and halves KV HBM read traffic.
    pub fn resolve(
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
    ) -> Result<Self> {
        Self::resolve_with_dcp(config, hw_infos, model_cfg, model_cfg.dcp_enabled)
    }

    /// Same as [`Self::resolve`], with an explicit override for Decode Context Parallelism.
    pub fn resolve_with_dcp(
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
        enable_dcp: bool,
    ) -> Result<Self> {
        Self::resolve_with_scheduler_config(
            config,
            hw_infos,
            model_cfg,
            enable_dcp,
            SchedulerPolicyConfig::default(),
        )
    }

    /// Resolves an execution plan with explicit DCP override and SGLang-aligned scheduler/cache policy.
    pub fn resolve_with_scheduler_config(
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
        enable_dcp: bool,
        scheduler: SchedulerPolicyConfig,
    ) -> Result<Self> {
        scheduler.validate()?;
        if !matches!(config.tp_size, 1 | 2 | 4 | 8) {
            bail!("tp_size must be 1, 2, 4, or 8 (got {})", config.tp_size);
        }
        if config.pp_size == 0 {
            bail!("pp_size must be >= 1");
        }
        if config.pp_size > 1 && !model_cfg.family.supports_pipeline_parallel() {
            bail!(
                "pipeline parallelism (pp_size={}) is not supported for model family {} (use pp_size=1)",
                config.pp_size,
                model_cfg.family.as_str()
            );
        }
        if !(0.1..=0.98).contains(&config.gpu_memory_util) {
            bail!(
                "gpu_memory_util must be in [0.1, 0.98] (got {})",
                config.gpu_memory_util
            );
        }
        if config.block_size == 0 || !config.block_size.is_power_of_two() {
            bail!(
                "block_size must be a power of 2 (got {})",
                config.block_size
            );
        }
        if config.mtp_steps > 7 {
            bail!("mtp_steps must be in 0..=7 (got {})", config.mtp_steps);
        }
        if !(config.hicache_cpu_gb >= 0.0 && config.hicache_cpu_gb.is_finite()) {
            bail!(
                "hicache_cpu_gb must be finite and >= 0.0 (got {})",
                config.hicache_cpu_gb
            );
        }

        let selected_ids = config.resolved_devices();
        if selected_ids.len() != config.tp_size && selected_ids.len() != config.world_size() {
            bail!(
                "selected devices ({:?}) count {} != local tp_size ({}) or world_size ({})",
                selected_ids,
                selected_ids.len(),
                config.tp_size,
                config.world_size()
            );
        }

        let mut selected_hw = Vec::with_capacity(selected_ids.len());
        for &dev_id in &selected_ids {
            let info = hw_infos
                .iter()
                .find(|h| h.device_id == dev_id)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "requested GPU device {dev_id} not found (detected {} GPUs)",
                        hw_infos.len()
                    )
                })?;
            selected_hw.push(info);
        }

        // 1. Validate SM70 hardware & clocks & ECC
        let strict_check = |msg: String, tag: &str| -> Result<()> {
            if config.strict_plan {
                bail!("{msg} [{tag}]");
            }
            warn!("{msg}");
            Ok(())
        };
        let mut min_clock = i32::MAX;
        let mut min_total_vram = u64::MAX;
        let mut min_free_vram = u64::MAX;
        for info in &selected_hw {
            if info.sm_major != 7 || info.sm_minor != 0 {
                strict_check(
                    format!(
                        "GPU {} ({}) is SM{}{}, expected SM70 (Tesla V100)",
                        info.device_id, info.name, info.sm_major, info.sm_minor
                    ),
                    "strict_plan=true forbids non-SM70 fallback",
                )?;
            }
            if info.sm_clock_mhz > 0 {
                min_clock = min_clock.min(info.sm_clock_mhz);
                if info.sm_clock_mhz < config.min_sm_clock_mhz {
                    strict_check(
                        format!(
                            "GPU {} SM clock {} MHz < min_sm_clock_mhz {} MHz (check nvidia-smi -lgc / power limit)",
                            info.device_id, info.sm_clock_mhz, config.min_sm_clock_mhz
                        ),
                        "strict_plan=true",
                    )?;
                }
            }
            if info.ecc_uncorrected > 0 {
                strict_check(
                    format!(
                        "GPU {} reports {} uncorrected ECC errors",
                        info.device_id, info.ecc_uncorrected
                    ),
                    "strict_plan=true",
                )?;
            }
            min_total_vram = min_total_vram.min(info.total_vram_bytes);
            min_free_vram = min_free_vram.min(info.free_vram_bytes);
        }
        if min_clock == i32::MAX {
            min_clock = 0;
        }

        // 2. Validate NVLink topology for TP > 1
        let mut nvlink_full_mesh = true;
        if config.tp_size > 1 {
            for info in &selected_hw {
                for &peer_id in &selected_ids {
                    if peer_id != info.device_id
                        && (info.nvlink_peers_mask & 1u32.checked_shl(peer_id as u32).unwrap_or(0))
                            == 0
                    {
                        nvlink_full_mesh = false;
                    }
                }
            }
            if !nvlink_full_mesh {
                warn!(
                    "NVLink full-mesh not detected across TP{} devices {:?}; using SM70 host-mapped zero-copy PCIe LL collectives (CUDA Graphs supported)",
                    config.tp_size, selected_ids
                );
            }
        }

        // 3. Validate model head & FFN sharding divisibility
        if !model_cfg.num_attention_heads.is_multiple_of(config.tp_size) {
            bail!(
                "num_attention_heads ({}) not divisible by tp_size ({})",
                model_cfg.num_attention_heads,
                config.tp_size
            );
        }
        if model_cfg.num_key_value_heads >= config.tp_size {
            if !model_cfg.num_key_value_heads.is_multiple_of(config.tp_size) {
                bail!(
                    "num_key_value_heads ({}) not divisible by tp_size ({})",
                    model_cfg.num_key_value_heads,
                    config.tp_size
                );
            }
        } else if !config.tp_size.is_multiple_of(model_cfg.num_key_value_heads) {
            bail!(
                "tp_size ({}) not divisible by num_key_value_heads ({})",
                config.tp_size,
                model_cfg.num_key_value_heads
            );
        }
        if model_cfg.num_gdn_layers() > 0
            && (!model_cfg
                .linear_num_key_heads
                .is_multiple_of(config.tp_size)
                || !model_cfg
                    .linear_num_value_heads
                    .is_multiple_of(config.tp_size))
        {
            bail!(
                "GDN heads (k={}, v={}) not divisible by tp_size ({})",
                model_cfg.linear_num_key_heads,
                model_cfg.linear_num_value_heads,
                config.tp_size
            );
        }
        if model_cfg.num_experts == 0 && !model_cfg.intermediate_size.is_multiple_of(config.tp_size)
        {
            bail!(
                "intermediate_size ({}) not divisible by tp_size ({})",
                model_cfg.intermediate_size,
                config.tp_size
            );
        }

        // 4. Deterministic capability-family kernel selection
        let gemm_kernel = match model_cfg.quant_scheme {
            QuantScheme::Nvfp4 => {
                if config.repack_qpn2_on_load {
                    "sm70_nvfp4_qpn2_decode + cublaslt_fp16_prefill"
                } else {
                    "sm70_nvfp4_raw_decode + cublaslt_fp16_prefill"
                }
            }
            QuantScheme::Fp8Block => "sm70_fp8_qpn8_decode + cublaslt_fp16_prefill",
            QuantScheme::Mxfp4 => "sm70_mxfp4_v41_decode + cublaslt_fp16_prefill",
            QuantScheme::Awq | QuantScheme::Gptq | QuantScheme::W4A16 => {
                if config.repack_qpn2_on_load {
                    "sm70_wna16_u4_qpn_decode + cublaslt_fp16_prefill"
                } else {
                    "sm70_wna16_u4_rowmajor_decode + cublaslt_fp16_prefill"
                }
            }
            QuantScheme::W8A16 => {
                if config.repack_qpn2_on_load {
                    "sm70_wna16_u8_qpn_decode + cublaslt_fp16_prefill"
                } else {
                    "sm70_wna16_u8_rowmajor_decode + cublaslt_fp16_prefill"
                }
            }
            QuantScheme::GgufNative => "sm70_gguf_dp4a_decode + cublaslt_fp16_prefill",
            QuantScheme::Fp16 => "cublas_fp16_fp32acc",
        };
        if model_cfg.family == ModelFamily::Qwen4Moe
            && !matches!(
                config.kv_codec,
                KvCodecKind::Fp16
                    | KvCodecKind::Fp8E4m3
                    | KvCodecKind::Int8PerTokenHead
                    | KvCodecKind::Tq4Nc
            )
        {
            bail!(
                "{} supports kv_codec fp16, fp8_e4m3, int8_per_token_head, or tq4_nc (got {})",
                model_cfg.family.as_str(),
                config.kv_codec.as_str()
            );
        }
        if model_cfg.family == ModelFamily::Mistral5
            && !matches!(
                config.kv_codec,
                KvCodecKind::Fp16 | KvCodecKind::Fp8E4m3 | KvCodecKind::Int8PerTokenHead
            )
        {
            bail!(
                "{} supports kv_codec fp16, fp8 (fp8_e4m3), or int8 (int8_per_token_head) (got {})",
                model_cfg.family.as_str(),
                config.kv_codec.as_str()
            );
        }
        if model_cfg.family == ModelFamily::Mistral5
            && (model_cfg.has_dflash2
                || crate::accel::pack_has_dflash2(&config.pack_dir)
                || crate::accel::pack_has_dflash2(&model_cfg.sources.pack_dir))
        {
            bail!(
                "Mistral 5 uses built-in MTP3 and does not yet support external DFlash2 drafters \
                 (repack without --dflash2-dir)"
            );
        }
        // A fixed-layout family reports the codec it really stores instead of echoing the flag.
        let kv_codec = model_cfg.family.resolve_kv_codec(config.kv_codec)?;
        // Rank init drops a requested L2 HiCache budget for a family without host offload, so
        // surface that here and plan with the budget that can actually be used.
        let (hicache_cpu_gb, hicache_note) = model_cfg
            .family
            .resolve_hicache_cpu_gb(config.hicache_cpu_gb);
        if let Some(note) = hicache_note {
            warn!("{note}");
        }
        // VRAM sizing and the remaining diagnostics must see the effective flags, not the raw ones.
        let effective = EngineConfig {
            kv_codec,
            hicache_cpu_gb,
            ..config.clone()
        };
        let attn_kernel = match model_cfg.family {
            ModelFamily::Qwen4Moe => match config.kv_codec {
                KvCodecKind::Fp16 => "flash_v100_paged_sm70 + qsa_4warp_zerospill",
                KvCodecKind::Fp8E4m3 => "flash_v100_paged_sm70 + qsa_sparse_fp8_e4m3",
                KvCodecKind::Int8PerTokenHead => "flash_v100_paged_sm70 + qsa_sparse_int8",
                KvCodecKind::Nvfp4Planar => "flash_v100_paged_sm70 + qsa_sparse_nvfp4",
                KvCodecKind::Tq4Nc => "flash_v100_paged_sm70 + qsa_sparse_tq4_nc_qo",
            },
            ModelFamily::Mistral5 => match kv_codec {
                KvCodecKind::Fp16 => "flash_v100_paged_sm70 + dsa_sparse_nope_dcp",
                KvCodecKind::Fp8E4m3 => "flash_v100_paged_sm70 + dsa_sparse_fp8_e4m3",
                KvCodecKind::Int8PerTokenHead => "flash_v100_paged_sm70 + dsa_sparse_int8",
                KvCodecKind::Nvfp4Planar | KvCodecKind::Tq4Nc => {
                    bail!(
                        "{} supports kv_codec fp16, fp8 (fp8_e4m3), or int8 (int8_per_token_head) (got {})",
                        model_cfg.family.as_str(),
                        kv_codec.as_str()
                    );
                }
            },
            ModelFamily::DeepseekV41 => "flash_v100_mla_dcp_int8_sm70",
            _ => "flash_v100_paged_sm70",
        };
        let moe_kernel = if model_cfg.num_experts > 0 {
            match model_cfg.quant_scheme {
                QuantScheme::Fp8Block => "sm70_moe_fused_fp8_block",
                QuantScheme::Nvfp4 => "sm70_moe_fused_nvfp4",
                QuantScheme::Mxfp4 => "sm70_moe_fused_mxfp4",
                QuantScheme::Awq | QuantScheme::Gptq | QuantScheme::W4A16 | QuantScheme::W8A16 => {
                    "sm70_moe_fused_wna16"
                }
                QuantScheme::GgufNative => "sm70_moe_fused_gguf",
                QuantScheme::Fp16 => "sm70_moe_fused_fp16",
            }
        } else {
            "none (dense)"
        };
        let ssm_kernel = if model_cfg.num_gdn_layers() > 0 {
            if model_cfg.family == ModelFamily::Mistral5 {
                "sm70_gdp_householder_fused"
            } else {
                "sm70_gdn_aot_fused"
            }
        } else {
            "none"
        };
        let comm_kernel = if config.tp_size == 1 {
            "single_gpu_noop"
        } else if nvlink_full_mesh {
            "nvlink_p2p_fused_ar_rmsnorm"
        } else {
            "pcie_host_mapped_ll_sm70"
        };

        let kernels = KernelSelection {
            gemm: gemm_kernel.to_string(),
            attention: attn_kernel.to_string(),
            moe: moe_kernel.to_string(),
            ssm: ssm_kernel.to_string(),
            kv_codec: kv_codec.as_str().to_string(),
            comm: comm_kernel.to_string(),
            sampler: "sm70_gpu_sampler_topk_topp".to_string(),
        };

        let accel = AccelerationRegistry::resolve(config, hw_infos, model_cfg);
        let mtp_steps = if accel.spec.active
            && matches!(
                accel.spec.policy,
                SpecAccelPolicy::DFlash2Parallel
                    | SpecAccelPolicy::MtpAutoregressive
                    | SpecAccelPolicy::DSparkMarkov
            ) {
            accel.spec_draft_steps
        } else {
            0
        };

        let dcp_size = if enable_dcp {
            Self::resolve_default_dcp_size(model_cfg, config.tp_size)
        } else {
            1
        };

        // 5. Exact per-rank VRAM budget, Mini-PD Prefill Lane, and VRAM-aware default concurrency
        //    (`config.max_concurrency == 0` auto-sizes down from 64 only when tight VRAM would
        //    starve context or GDN prefix snapshots; explicit `--max-concurrency N` is honored).
        let first = selected_hw[0];
        let spec_budget = (accel.spec.policy, mtp_steps);
        let budget = resolve_budget_and_concurrency(
            &effective,
            model_cfg,
            first,
            nvlink_full_mesh,
            spec_budget,
            dcp_size,
            min_total_vram,
            min_free_vram,
        )?;
        let resolved_max_concurrency = budget.max_concurrency;
        let resolved_prefill_chunk = budget.prefill_chunk;
        let vram = budget.vram;
        let prefill_lane = budget.prefill_lane;
        if vram.num_kv_blocks < 16 {
            let gib = 1024.0 * 1024.0 * 1024.0;
            let total_gib = min_total_vram as f64 / gib;
            let free_gib = min_free_vram as f64 / gib;
            let usable_gib = vram.usable_vram_bytes as f64 / gib;
            let weights_gib = vram.estimated_weights_bytes as f64 / gib;
            let scratch_gib = vram.activation_workspace_bytes as f64 / gib;
            let gdn_gib = vram.gdn_state_bytes as f64 / gib;
            let occupied_hint = if min_total_vram > 0 && min_free_vram * 5 < min_total_vram * 4 {
                format!(
                    "; note: only {free_gib:.2}/{total_gib:.2} GiB GPU VRAM is currently free \
                     (another process may be occupying {:.2} GiB)",
                    min_total_vram.saturating_sub(min_free_vram) as f64 / gib
                )
            } else {
                String::new()
            };
            bail!(
                "insufficient VRAM for KV cache: only {} blocks ({} tokens) available after {weights_gib:.2} GiB weights \
                 (usable={usable_gib:.2} GiB of {total_gib:.2} GiB total / {free_gib:.2} GiB free, \
                 scratch+reserves={scratch_gib:.2} GiB, gdn={gdn_gib:.2} GiB; \
                 try --kv-codec fp8/int8, lower --max-concurrency, or higher --gpu-memory-util){occupied_hint}",
                vram.num_kv_blocks,
                vram.kv_capacity_tokens,
            );
        }
        vram.validate_requested_max_context(&effective, model_cfg, dcp_size)?;

        let graph_buckets = if config.enable_cudagraph {
            DEFAULT_GRAPH_BUCKETS
                .into_iter()
                .filter(|&b| b <= resolved_max_concurrency.max(1))
                .collect()
        } else {
            Vec::new()
        };

        let native_ctx = if model_cfg.max_position_embeddings > 0 {
            model_cfg.max_position_embeddings
        } else {
            32_768
        };
        let resolved_max_context = if config.max_context > 0 {
            config.max_context
        } else {
            let kv_cap = (vram.kv_capacity_tokens / config.block_size) * config.block_size;
            native_ctx
                .min(kv_cap.max(config.block_size))
                .max(config.block_size)
        };
        if let Some(msg) = format_tight_capacity_warning(
            model_cfg.num_gdn_layers() > 0,
            config.enable_prefix_cache,
            !budget.auto_concurrency,
            resolved_max_concurrency,
            config.max_context,
            native_ctx,
            resolved_max_context,
            budget.prefix_gdn_slots_est,
            effective.kv_codec,
        ) {
            warn!("{msg}");
        }

        let spec_dynamic =
            accel.spec.active && spec_dynamic_active(config, model_cfg, accel.spec_draft_steps);
        Ok(Self {
            model_family: model_cfg.family,
            architecture: model_cfg.architecture.clone(),
            quant_scheme: model_cfg.quant_scheme,
            tp_size: config.tp_size,
            pp_size: config.pp_size,
            dcp_size,
            devices: selected_ids,
            gpu_name: first.name.clone(),
            sm_version: format!("SM{}{}", first.sm_major, first.sm_minor),
            min_observed_sm_clock_mhz: min_clock,
            nvlink_full_mesh,
            kv_codec,
            block_size: config.block_size,
            max_context: resolved_max_context,
            max_concurrency: resolved_max_concurrency,
            prefill_chunk: resolved_prefill_chunk,
            enable_cudagraph: config.enable_cudagraph,
            enable_prefix_cache: config.enable_prefix_cache,
            hicache_cpu_gb,
            spec_dynamic,
            mtp_steps,
            graph_buckets,
            kernels,
            vram,
            accel,
            prefill_lane,
            scheduler,
        })
    }
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "plan_flags_tests.rs"]
mod flag_tests;
