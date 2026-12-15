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

pub const DEFAULT_GRAPH_BUCKETS: [usize; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

pub use crate::capacity::VramBudget;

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
}

impl SM70ExecutionPlan {
    /// Resolves default Decode Context Parallelism (`dcp_size`) for MoE/MLA models whose
    /// `num_key_value_heads < tp_size` (e.g. Qwen4-35B with 2 KV heads on TP=4 -> `dcp_size = 2`;
    /// DeepSeek-V4.1 MLA with 1 shared compressed KV latent on TP=4 -> `dcp_size = 4`).
    pub fn resolve_default_dcp_size(model_cfg: &ModelConfig, tp_size: usize) -> usize {
        if model_cfg.family == ModelFamily::DeepseekV41
            && tp_size > 1
            && tp_size.is_power_of_two()
            && tp_size <= 8
        {
            return tp_size;
        }
        if model_cfg.family == ModelFamily::Qwen4Moe
            && model_cfg.num_experts > 0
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
        if !matches!(config.tp_size, 1 | 2 | 4 | 8) {
            bail!("tp_size must be 1, 2, 4, or 8 (got {})", config.tp_size);
        }
        if config.pp_size == 0 {
            bail!("pp_size must be >= 1");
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
                strict_check(
                    format!(
                        "NVLink full-mesh not detected across TP{} devices {:?}",
                        config.tp_size, selected_ids
                    ),
                    "strict_plan=true forbids PCIe fallback",
                )?;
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
                KvCodecKind::Fp16 | KvCodecKind::Fp8E4m3 | KvCodecKind::Int8PerTokenHead
            )
        {
            bail!(
                "Qwen4Moe supports kv_codec fp16, fp8_e4m3, or int8_per_token_head (got {})",
                config.kv_codec.as_str()
            );
        }
        let attn_kernel = match model_cfg.family {
            ModelFamily::Qwen4Moe => match config.kv_codec {
                KvCodecKind::Fp16 => "flash_v100_paged_sm70 + qsa_4warp_zerospill",
                KvCodecKind::Fp8E4m3 => "flash_v100_paged_sm70 + qsa_sparse_fp8_e4m3",
                KvCodecKind::Int8PerTokenHead => "flash_v100_paged_sm70 + qsa_sparse_int8",
                KvCodecKind::Nvfp4Planar => "flash_v100_paged_sm70 + qsa_sparse_nvfp4",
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
            "sm70_gdn_aot_fused"
        } else {
            "none"
        };
        let comm_kernel = if config.tp_size == 1 {
            "single_gpu_noop"
        } else if nvlink_full_mesh {
            "nvlink_p2p_fused_ar_rmsnorm"
        } else {
            "nccl_allreduce_fallback"
        };

        let kernels = KernelSelection {
            gemm: gemm_kernel.to_string(),
            attention: attn_kernel.to_string(),
            moe: moe_kernel.to_string(),
            ssm: ssm_kernel.to_string(),
            kv_codec: config.kv_codec.as_str().to_string(),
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

        // 5. Exact per-rank VRAM budget calculation. Step down `prefill_chunk` in powers of 2
        //    (down to 512) only when a tight VRAM budget (e.g., 2x16GB V100) would starve KV
        //    blocks, while keeping full 4096 on spacious 32GB GPUs.
        let min_kv_blocks = if config.max_context > 0 {
            config
                .max_context
                .div_ceil(config.block_size)
                .saturating_add(1)
        } else {
            512
        };
        let mut resolved_prefill_chunk = config.prefill_chunk.max(1);
        let spec_budget = (accel.spec.policy, mtp_steps);
        let mut vram = compute_vram_budget(
            config,
            model_cfg,
            spec_budget,
            dcp_size,
            resolved_prefill_chunk,
            min_total_vram,
            min_free_vram,
        )?;
        while vram.num_kv_blocks < min_kv_blocks && resolved_prefill_chunk > 512 {
            let next_chunk = (resolved_prefill_chunk / 2).max(512);
            let candidate = compute_vram_budget(
                config,
                model_cfg,
                spec_budget,
                dcp_size,
                next_chunk,
                min_total_vram,
                min_free_vram,
            )?;
            if candidate.num_kv_blocks > vram.num_kv_blocks {
                resolved_prefill_chunk = next_chunk;
                vram = candidate;
            } else {
                break;
            }
        }
        if vram.num_kv_blocks < 16 {
            bail!(
                "insufficient VRAM for KV cache: only {} blocks ({} tokens) available after {:.2} GiB weights",
                vram.num_kv_blocks,
                vram.kv_capacity_tokens,
                vram.estimated_weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
            );
        }

        let graph_buckets = if config.enable_cudagraph {
            DEFAULT_GRAPH_BUCKETS
                .into_iter()
                .filter(|&b| b <= config.max_concurrency.max(1))
                .collect()
        } else {
            Vec::new()
        };

        let resolved_max_context = if config.max_context > 0 {
            config.max_context
        } else {
            let native = if model_cfg.max_position_embeddings > 0 {
                model_cfg.max_position_embeddings
            } else {
                32_768
            };
            let kv_cap = (vram.kv_capacity_tokens / config.block_size) * config.block_size;
            native
                .min(kv_cap.max(config.block_size))
                .max(config.block_size)
        };

        let first = selected_hw[0];
        let mut lane_cfg = config.clone();
        lane_cfg.prefill_chunk = resolved_prefill_chunk;
        let prefill_lane = PrefillLanePlan::resolve_for_plan(
            &lane_cfg,
            first,
            model_cfg,
            nvlink_full_mesh,
            vram.kv_cache_bytes,
        );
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
            kv_codec: config.kv_codec,
            block_size: config.block_size,
            max_context: resolved_max_context,
            max_concurrency: config.max_concurrency,
            prefill_chunk: resolved_prefill_chunk,
            enable_cudagraph: config.enable_cudagraph,
            enable_prefix_cache: config.enable_prefix_cache,
            hicache_cpu_gb: config.hicache_cpu_gb,
            spec_dynamic,
            mtp_steps,
            graph_buckets,
            kernels,
            vram,
            accel,
            prefill_lane,
        })
    }
}

fn compute_vram_budget(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    spec_budget: (SpecAccelPolicy, usize),
    dcp_size: usize,
    prefill_chunk: usize,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
) -> Result<VramBudget> {
    let (spec_policy, mtp_steps) = spec_budget;
    // The user limit is a fraction of physical VRAM. Do not charge the CUDA context
    // against that fraction a second time on an otherwise idle GPU.
    let requested_bytes = ((total_vram_bytes as f64) * f64::from(config.gpu_memory_util)) as u64;
    let usable_vram_bytes = requested_bytes.min(free_vram_bytes);

    // Estimate per-rank weight footprint (bytes per param for linear layers).
    let bits_or = |fallback: f64| {
        if model_cfg.quant_bits_per_weight > 0.0 {
            (model_cfg.quant_bits_per_weight as f64) / 8.0
        } else {
            fallback
        }
    };
    let bytes_per_linear_param = match model_cfg.quant_scheme {
        QuantScheme::Nvfp4 | QuantScheme::Mxfp4 => 0.5625_f64, // 4b code + 8b/16 scale
        QuantScheme::Awq | QuantScheme::Gptq | QuantScheme::W4A16 | QuantScheme::GgufNative => {
            bits_or(0.5625_f64)
        }
        QuantScheme::W8A16 => bits_or(1.03125_f64),
        QuantScheme::Fp8Block => 1.02_f64,
        QuantScheme::Fp16 => 2.0_f64,
    };

    let tp = config.tp_size as f64;
    let pp = config.pp_size.max(1) as f64;
    let h = model_cfg.hidden_size as f64;
    let vocab_bytes = (model_cfg.vocab_size as f64) * h * 2.0; // FP16
    let lm_head_bytes = if model_cfg.tie_word_embeddings {
        0.0
    } else if config.tp_size > 1 && model_cfg.vocab_size.is_multiple_of(config.tp_size) {
        vocab_bytes / tp
    } else {
        vocab_bytes
    };
    // With PP > 1, embed_tokens lives on stage 0 and lm_head on stage PP-1 (never both on one rank).
    let embed_and_lm_bytes = if config.pp_size > 1 {
        vocab_bytes.max(lm_head_bytes)
    } else {
        vocab_bytes + lm_head_bytes
    };

    let n_gdn = model_cfg.num_gdn_layers() as f64;
    let n_full = model_cfg.num_full_attention_layers() as f64;
    let gdn_params_per_layer = h
        * ((model_cfg.gdn_qkv_dim()
            + model_cfg.gdn_v_dim()
            + 2 * model_cfg.linear_num_value_heads
            + model_cfg.gdn_v_dim()) as f64);
    let q_mult = if model_cfg.attn_output_gate { 2.0 } else { 1.0 };
    let full_q_dim = (model_cfg.num_attention_heads * model_cfg.head_dim) as f64;
    let full_kv_dim = (model_cfg.num_key_value_heads * model_cfg.head_dim) as f64;
    let full_params_per_layer = h * (q_mult * full_q_dim + 2.0 * full_kv_dim + full_q_dim);

    let mlp_params_per_layer = if model_cfg.num_experts > 0 {
        (model_cfg.num_experts as f64) * 3.0 * h * (model_cfg.moe_intermediate_size as f64)
            + 3.0 * h * (model_cfg.shared_expert_intermediate_size as f64)
    } else {
        3.0 * h * (model_cfg.intermediate_size as f64)
    };

    let total_linear_params = n_gdn * gdn_params_per_layer
        + n_full * full_params_per_layer
        + (model_cfg.num_hidden_layers as f64) * mlp_params_per_layer;
    let sharded_linear_bytes = (total_linear_params / (tp * pp)) * bytes_per_linear_param;

    let mtp_weight_bytes = if mtp_steps > 0 {
        if model_cfg.family == ModelFamily::DeepseekV41 {
            // DSpark5 sidecar lives on the final PP stage (~2.0 GiB/rank on TP4).
            2.0 * 1024.0 * 1024.0 * 1024.0
        } else {
            let mtp_fc_params = 2.0 * h * h;
            ((mtp_fc_params + full_params_per_layer + mlp_params_per_layer) / tp) * 2.0
        }
    } else {
        0.0
    };

    let gemma4_ple_vision_bytes = if model_cfg.family == ModelFamily::Gemma4 {
        let ple_bytes = if model_cfg.num_experts == 0 && model_cfg.hidden_size <= 2560 {
            (model_cfg.vocab_size as f64) * (model_cfg.num_hidden_layers as f64) * 256.0 * 2.0
        } else {
            0.0
        };
        ple_bytes + (1.5 * 1024.0 * 1024.0 * 1024.0)
    } else {
        0.0
    };

    // Add 3% alignment + norm + conv headroom.
    let estimated_weights_bytes =
        ((embed_and_lm_bytes + sharded_linear_bytes + mtp_weight_bytes + gemma4_ple_vision_bytes)
            * 1.03)
            .ceil() as u64;

    // Pre-allocated activation scratch + dequant workspace (zero runtime cudaMalloc).
    let max_tokens = prefill_chunk.max(config.max_concurrency).max(256) as u64;
    let inter_local = (model_cfg.intermediate_size / config.tp_size).max(1024) as u64;
    let h_u64 = model_cfg.hidden_size as u64;
    // Hidden/residual/QKV/MLP buffers + dequant/cuBLASLt workspace + logits buffer.
    // Quantized prefill GEMMs strip-chunk along N when workspace is smaller than the full
    // gate+up tile, matching `Qwen35Scratch::d_workspace`'s 256 MiB cap + GDN WY / FP8 prepack
    // room so TP=1/TP=2 scale to `prefill_chunk=2048/4096` without over-reserving or OOMing.
    let act_buffers = max_tokens * (8 * h_u64 + 4 * inter_local) * 2;
    let logits_bytes = (config.max_concurrency.max(16) as u64) * (model_cfg.vocab_size as u64) * 4;
    let largest_w_fp16 = (2 * inter_local).max(h_u64) * h_u64 * 2;
    let fused_gu_extra = max_tokens * (2 * inter_local) * 2;
    let prefill_fused_gu_ws = largest_w_fp16
        .saturating_add(fused_gu_extra)
        .min(256 * 1024 * 1024);
    let gdn_wy_ws = if model_cfg.num_gdn_layers() > 0 {
        let k_h = (model_cfg.linear_num_key_heads / config.tp_size).max(1) as u64;
        let v_h = (model_cfg.linear_num_value_heads / config.tp_size).max(1) as u64;
        max_tokens.saturating_mul(k_h * 512 + v_h * 1160)
    } else {
        0
    };
    let fp8_prepack_ws = largest_w_fp16 / 2;
    let dequant_workspace: u64 = (256 * 1024 * 1024).max(
        prefill_fused_gu_ws
            .max(gdn_wy_ws)
            .max(fp8_prepack_ws)
            .saturating_add(4 * 1024 * 1024),
    );
    let cuda_runtime_overhead: u64 = 512 * 1024 * 1024;
    let dcp_scratch_bytes: u64 = if dcp_size > 1 {
        let local_q = (model_cfg.num_attention_heads / config.tp_size).max(1) as u64;
        let q_slice = max_tokens * local_q * (model_cfg.head_dim as u64) * 2;
        let slot_bytes = (q_slice + max_tokens * local_q * 4).next_multiple_of(16);
        let send_bytes = if dcp_size == 2 {
            slot_bytes
        } else {
            (dcp_size as u64) * slot_bytes
        };
        (config.tp_size as u64) * (q_slice + send_bytes)
            + (dcp_size as u64) * slot_bytes
            + max_tokens * 4
    } else {
        0
    };
    let activation_workspace_bytes =
        act_buffers + logits_bytes + dequant_workspace + cuda_runtime_overhead + dcp_scratch_bytes;

    // GDN recurrent state pool per rank (decoupled physical slots when 3-in-1 verify replay holds).
    let gdn_replay = mtp_steps > 0
        && mtp_steps < 8
        && model_cfg.linear_key_head_dim == 128
        && model_cfg.linear_value_head_dim == 128
        && model_cfg.linear_conv_kernel_dim == 4;
    let mtp_gdn_slots = if mtp_steps > 0 && !gdn_replay {
        (config.max_concurrency.clamp(1, 16) * (mtp_steps + 2) + 4) as u64
    } else {
        0
    };
    let gdn_slots = ((config.max_concurrency + 4) as u64).max(mtp_gdn_slots) + 1;
    let local_qkv = (model_cfg.gdn_qkv_dim() / config.tp_size) as u64;
    let local_k_heads = (model_cfg.linear_num_key_heads / config.tp_size) as u64;
    let local_v_heads = (model_cfg.linear_num_value_heads / config.tp_size) as u64;
    let conv_per_slot = local_qkv * (model_cfg.linear_conv_kernel_dim.saturating_sub(1) as u64) * 2;
    let ssm_per_slot = local_v_heads
        * (model_cfg.linear_key_head_dim as u64)
        * (model_cfg.linear_value_head_dim as u64)
        * 4;
    let gdn_slot_bytes = (model_cfg.num_gdn_layers() as u64) * (conv_per_slot + ssm_per_slot);
    let gdn_prefix_slots = if config.enable_prefix_cache && gdn_slot_bytes > 0 {
        ((384 * 1024 * 1024) / gdn_slot_bytes).min(16)
    } else {
        0
    };
    let gdn_replay_bytes = if gdn_replay && model_cfg.num_gdn_layers() > 0 {
        let spec_b = config.max_concurrency.clamp(1, 16) as u64;
        let per_layer =
            2 * spec_b * 8 * (local_k_heads * 512 + local_v_heads * 520 + local_qkv * 2);
        (model_cfg.num_gdn_layers() as u64) * per_layer
    } else {
        0
    };
    let gdn_state_bytes = (gdn_slots + gdn_prefix_slots) * gdn_slot_bytes + gdn_replay_bytes;

    let reserved = estimated_weights_bytes
        .saturating_add(activation_workspace_bytes)
        .saturating_add(gdn_state_bytes);
    let kv_cache_bytes = usable_vram_bytes.saturating_sub(reserved);

    // Per-block KV size across full-attention layers owned by this PP stage (+ MTP/DSpark layers).
    let mtp_kv_layers = match (mtp_steps > 0, model_cfg.family) {
        (true, ModelFamily::Inkling2 | ModelFamily::Qwen4Moe) => {
            model_cfg.mtp_num_hidden_layers.max(1) as u64
        }
        (true, _) => 1u64,
        (false, _) => 0u64,
    };
    let local_full_layers = model_cfg.num_kv_layers().div_ceil(config.pp_size.max(1));
    let full_layers = (local_full_layers as u64 + mtp_kv_layers).max(1);
    let local_kv_heads = (model_cfg.num_key_value_heads / config.tp_size).max(1) as u64;
    let head_dim = model_cfg.head_dim as u64;
    let block_size = config.block_size as u64;
    let kv_bpe_x2 = config.kv_codec.bytes_per_elem_x2() as u64;
    let data_per_kv = (block_size * local_kv_heads * head_dim * kv_bpe_x2) / 2;
    let scale_per_kv = if config.kv_codec.has_scales() {
        block_size * local_kv_heads * 4
    } else {
        0
    };
    let dcp_div = dcp_size.max(1) as u64;
    let kv_block_bytes = if model_cfg.family == ModelFamily::Qwen4Moe {
        let qsa_layers = (local_full_layers as u64).max(1);
        let main_bytes = (qsa_layers * 2 * (data_per_kv + scale_per_kv)) / dcp_div;
        let qsa_idx_bytes = if model_cfg.has_qsa_layers() {
            qsa_layers * (block_size / 4).max(1) * 256
        } else {
            0
        };
        let spec_kv_bytes = if mtp_steps == 0 {
            0
        } else if spec_policy == SpecAccelPolicy::DFlash2Parallel {
            let df_data = (block_size * local_kv_heads * 128 * kv_bpe_x2) / 2;
            5 * 2 * (df_data + scale_per_kv)
        } else {
            (mtp_kv_layers * 2 * (data_per_kv + scale_per_kv)) / dcp_div
        };
        main_bytes + qsa_idx_bytes + spec_kv_bytes
    } else if model_cfg.family == ModelFamily::DeepseekV41 {
        // Per-64-group symmetric INT8 compressed KV (512B + 32B scales = 544B/row) +
        // INT8 indexer K (128B + 8B scales = 136B/row) = 680B/comp_row, sharded across DCP.
        // The 128-token FP16 sliding window lives in a fixed ~185 MiB ring (0 bytes/KV-block).
        // On PP=4 (10,10,10,10), every stage owns 1.0 comp_row/token (2x ratio-2 or 1x ratio-1);
        // single-stage PP=1 owns 2.5 comp_rows/token (3x ratio-2 + 1x ratio-1).
        let comp_rows_per_block = if config.pp_size >= 4 && model_cfg.num_hidden_layers == 40 {
            block_size
        } else {
            (block_size * 5) / 2
        };
        (comp_rows_per_block * 680).div_ceil(dcp_div)
    } else {
        full_layers * 2 * (data_per_kv + scale_per_kv)
    };
    let num_kv_blocks = kv_cache_bytes.checked_div(kv_block_bytes).unwrap_or(0) as usize;
    // Every arena reserves its last physical block for padded graph rows.
    let kv_capacity_tokens = num_kv_blocks
        .saturating_sub(1)
        .saturating_mul(config.block_size);

    Ok(VramBudget {
        total_vram_bytes,
        usable_vram_bytes,
        estimated_weights_bytes,
        activation_workspace_bytes,
        gdn_state_bytes,
        kv_cache_bytes: (num_kv_blocks as u64) * kv_block_bytes,
        kv_block_bytes,
        num_kv_blocks,
        kv_capacity_tokens,
    })
}

#[cfg(test)]
#[path = "plan_tests.rs"]
mod tests;
