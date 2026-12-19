// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Layer 3 Declarative Same-GPU Mini-PD Prefill Lane Planner.

//! Pure declarative planner for Same-GPU Mini-PD (hardware SM-partitioned
//! Prefill Lane via CUDA 12.5+ Green Contexts). Zero FFI, zero `unsafe`,
//! zero production `.unwrap()/.expect()`.

use onecat_ops::DeviceInfo;
use serde::{Deserialize, Serialize};

use crate::config::{EngineConfig, KvCodecKind};
use crate::model_config::{ModelConfig, ModelFamily};

pub const DEFAULT_MIN_PROMPT_TOKENS: usize = 2048;
pub const DEFAULT_CHUNK_RESTRICTED: usize = 1024;
pub const DEFAULT_CHUNK_FULL: usize = 2048;
pub const SPACIOUS_CHUNK_FULL: usize = 4096;
pub const SPACIOUS_LANE_MIN_FREE_VRAM_BYTES: u64 = 12 * 1024 * 1024 * 1024;
pub const DEFAULT_MAX_CONCURRENT_JOBS: usize = 4;
pub const DEFAULT_RESTRICTED_SM_PCT: i32 = 60;
/// Smallest Qwen4 lane partition worth running beside the 64-SM HC Main Decode partition.
pub const MIN_QWEN4_LANE_SMS: i32 = 32;
pub const MIN_KV_HEADROOM_BYTES: usize = 2 * 1024 * 1024 * 1024;
pub const LANE_ACTIVATION_SCRATCH_BYTES: usize = 256 * 1024 * 1024;
pub const LANE_COMM_STAGING_BYTES: usize = 96 * 1024 * 1024;
pub const LANE_CUBLAS_HANDLE_BYTES: usize = 32 * 1024 * 1024;

/// Dynamic SM execution tier selected per Prefill Lane chunk.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PrefillLaneTier {
    /// Main Decode is idle: run on full GPU with larger chunks (`chunk_full`).
    Full,
    /// Main Decode is active: confine to hardware SM partition (`restricted_sms`).
    Restricted,
}

/// Declarative Same-GPU Mini-PD Prefill Lane execution plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillLanePlan {
    pub enabled: bool,
    pub min_prompt_tokens: usize,
    pub restricted_sms: i32,
    pub full_sms: i32,
    pub chunk_restricted: usize,
    pub chunk_full: usize,
    pub max_concurrent_jobs: usize,
    pub estimated_vram_reserve_bytes: usize,
    pub disabled_reason: Option<String>,
}

impl PrefillLanePlan {
    /// Hardware SM partition `(min_sms, step_sms)` granularity by compute capability.
    #[inline]
    pub const fn sm_granularity(sm_major: i32, _sm_minor: i32) -> (i32, i32) {
        if sm_major >= 9 {
            (8, 8)
        } else if sm_major >= 8 {
            (4, 2)
        } else if sm_major >= 7 {
            (2, 2)
        } else {
            (1, 1)
        }
    }

    /// Round a requested SM count up to the architecture's hardware partition granularity.
    #[inline]
    pub const fn round_up_granularity(sms: i32, sm_major: i32, sm_minor: i32) -> i32 {
        let (min_sm, step_sm) = Self::sm_granularity(sm_major, sm_minor);
        let base = if sms < min_sm { min_sm } else { sms };
        if step_sm <= 1 {
            return base;
        }
        let rem = base % step_sm;
        if rem == 0 {
            base
        } else {
            base + (step_sm - rem)
        }
    }

    /// Resolve a deterministic Same-GPU Mini-PD plan from topology and VRAM headroom.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        total_sms: i32,
        sm_major: i32,
        sm_minor: i32,
        free_vram_bytes: u64,
        tp_size: usize,
        all_p2p: bool,
        max_concurrency: usize,
        driver_supports_green_ctx: bool,
    ) -> Self {
        let full_sms = total_sms.max(0);
        let (min_sm, step_sm) = Self::sm_granularity(sm_major, sm_minor);
        let raw_restricted = full_sms.saturating_mul(DEFAULT_RESTRICTED_SM_PCT) / 100;
        let mut restricted_sms = if full_sms > min_sm {
            Self::round_up_granularity(raw_restricted, sm_major, sm_minor)
        } else {
            0
        };
        if restricted_sms >= full_sms && full_sms > min_sm {
            let down = full_sms - step_sm;
            restricted_sms = if down >= min_sm { down } else { 0 };
        }

        let comm_bytes = if tp_size > 1 {
            LANE_COMM_STAGING_BYTES
        } else {
            0
        };
        let estimated_vram_reserve_bytes = LANE_ACTIVATION_SCRATCH_BYTES
            .saturating_add(comm_bytes)
            .saturating_add(LANE_CUBLAS_HANDLE_BYTES);
        let min_required_free =
            (estimated_vram_reserve_bytes as u64).saturating_add(MIN_KV_HEADROOM_BYTES as u64);

        let disabled_reason = if max_concurrency < 2 {
            Some("max_concurrency < 2 (no concurrent decode stream to isolate)".to_string())
        } else if !driver_supports_green_ctx {
            Some("CUDA 12.5+ Green Context SM partitioning unsupported by host driver".to_string())
        } else if sm_major < 7 {
            Some(format!(
                "SM{sm_major}{sm_minor} lacks Volta+ hardware SM partitioning support"
            ))
        } else if restricted_sms <= 0 || restricted_sms >= full_sms {
            Some(format!(
                "insufficient SMs ({full_sms}) for sub-GPU partitioning (min {min_sm})"
            ))
        } else if tp_size > 1 && !all_p2p {
            Some(format!(
                "TP={tp_size} Prefill Lane requires full-mesh NVLink P2P topology"
            ))
        } else if free_vram_bytes < min_required_free {
            Some(format!(
                "free VRAM ({free_vram_bytes} B) below min ({min_required_free} B)"
            ))
        } else {
            None
        };

        Self {
            enabled: disabled_reason.is_none(),
            min_prompt_tokens: DEFAULT_MIN_PROMPT_TOKENS,
            restricted_sms,
            full_sms,
            chunk_restricted: DEFAULT_CHUNK_RESTRICTED,
            chunk_full: DEFAULT_CHUNK_FULL,
            max_concurrent_jobs: DEFAULT_MAX_CONCURRENT_JOBS,
            estimated_vram_reserve_bytes,
            disabled_reason,
        }
    }

    /// Choose `Full` when Main Decode is idle (`main_active_seqs == 0`), else `Restricted`.
    #[inline]
    pub const fn select_tier(&self, main_active_seqs: usize) -> PrefillLaneTier {
        if main_active_seqs == 0 {
            PrefillLaneTier::Full
        } else {
            PrefillLaneTier::Restricted
        }
    }

    #[inline]
    pub const fn chunk_size_for_tier(&self, tier: PrefillLaneTier) -> usize {
        match tier {
            PrefillLaneTier::Full => self.chunk_full,
            PrefillLaneTier::Restricted => self.chunk_restricted,
        }
    }

    #[inline]
    pub const fn sms_for_tier(&self, tier: PrefillLaneTier) -> i32 {
        match tier {
            PrefillLaneTier::Full => self.full_sms,
            PrefillLaneTier::Restricted => self.restricted_sms,
        }
    }

    #[inline]
    pub const fn decode_reserved_sms(&self) -> i32 {
        self.full_sms.saturating_sub(self.restricted_sms)
    }

    #[inline]
    pub const fn should_offload(&self, prompt_tokens: usize) -> bool {
        self.enabled && prompt_tokens >= self.min_prompt_tokens
    }

    /// Resolves a `PrefillLanePlan` for an `SM70ExecutionPlan` prior to live driver probing.
    pub fn resolve_for_plan(
        config: &EngineConfig,
        first_gpu: &DeviceInfo,
        model_cfg: &ModelConfig,
        nvlink_full_mesh: bool,
        post_weights_free_vram_bytes: u64,
    ) -> Self {
        let mut plan = Self::resolve(
            first_gpu.sm_count,
            first_gpu.sm_major,
            first_gpu.sm_minor,
            post_weights_free_vram_bytes,
            config.tp_size,
            nvlink_full_mesh,
            config.max_concurrency,
            true,
        );
        let chunk_cap = config.prefill_chunk.max(1);
        let flash_spacious_min_bytes: u64 =
            if model_cfg.has_dflash2 && config.kv_codec == KvCodecKind::Fp16 {
                4_200 * 1024 * 1024
            } else {
                3_584 * 1024 * 1024
            };
        let spacious_vram = post_weights_free_vram_bytes >= SPACIOUS_LANE_MIN_FREE_VRAM_BYTES
            || (matches!(
                model_cfg.family,
                ModelFamily::Qwen4Moe | ModelFamily::Mistral5
            ) && model_cfg.num_experts >= 512
                && first_gpu.total_vram_bytes >= 28 * 1024 * 1024 * 1024
                && post_weights_free_vram_bytes >= flash_spacious_min_bytes);
        let target_chunk_full = if spacious_vram {
            SPACIOUS_CHUNK_FULL
        } else {
            DEFAULT_CHUNK_FULL
        };
        plan.chunk_full = target_chunk_full.min(chunk_cap);
        plan.chunk_restricted = plan.chunk_restricted.min(plan.chunk_full);
        if config.pp_size > 1 {
            plan.disable("PP > 1 pipeline parallelism disables Same-GPU Mini-PD");
        } else if !matches!(
            model_cfg.family,
            ModelFamily::Qwen4Moe | ModelFamily::Qwen35Dense | ModelFamily::Mistral5
        ) || (model_cfg.family == ModelFamily::Qwen35Dense
            && model_cfg.num_gdn_layers() == 0)
        {
            plan.disable(format!(
                "model family {} does not enable Same-GPU Mini-PD Prefill Lane",
                model_cfg.family.as_str()
            ));
        } else if plan.enabled && model_cfg.family == ModelFamily::Qwen35Dense {
            // On spacious 32GB+ dense hosts (chunk_full == 4096), allow up to 8 concurrent lane
            // jobs (CPU-only metadata backed by already-budgeted KV/GDN/MTP slots) and 2048-token
            // restricted chunks so single-chunk C8/C9 bursts demote cleanly onto the 48-SM lane
            // while decoders stream stall-free on the complementary 32 SMs (RSI-0021).
            if spacious_vram {
                plan.max_concurrent_jobs =
                    config.max_concurrency.clamp(DEFAULT_MAX_CONCURRENT_JOBS, 8);
                plan.chunk_restricted = 2048.min(plan.chunk_full);
            }
            // Dense hybrid models at TP=1/TP=2 (e.g., 27B `inter_local=17408/8704`) allocate a
            // second `Qwen35Scratch` on the Prefill Lane whose `d_workspace` + activations exceed
            // the 256 MiB baseline (`~550 MiB` at TP=2, `~980 MiB` at TP=1). Reserve the real
            // lane scratch footprint so KV budgeting never over-allocates and OOMs.
            let tp = config.tp_size.max(1);
            let h = model_cfg.hidden_size;
            let inter_local = model_cfg.intermediate_size / tp;
            let max_t = plan.chunk_full.max(1);
            let lane_largest_w = (2 * inter_local).max(h).saturating_mul(h).saturating_mul(2);
            let lane_fused_gu = max_t.saturating_mul(2 * inter_local).saturating_mul(2);
            let lane_ws = lane_largest_w
                .saturating_add(lane_fused_gu)
                .saturating_add(4 * 1024 * 1024)
                .max(32 * 1024 * 1024);
            let lane_acts = max_t
                .saturating_mul(
                    6usize
                        .saturating_mul(h)
                        .saturating_add(5usize.saturating_mul(inter_local)),
                )
                .saturating_mul(2);
            let lane_scratch = LANE_ACTIVATION_SCRATCH_BYTES.max(lane_ws.saturating_add(lane_acts));
            let comm_bytes = if tp > 1 { LANE_COMM_STAGING_BYTES } else { 0 };
            plan.estimated_vram_reserve_bytes = lane_scratch
                .saturating_add(comm_bytes)
                .saturating_add(LANE_CUBLAS_HANDLE_BYTES);
            let min_required = (plan.estimated_vram_reserve_bytes as u64)
                .saturating_add(MIN_KV_HEADROOM_BYTES as u64);
            if post_weights_free_vram_bytes < min_required {
                plan.disable(format!(
                    "free VRAM ({post_weights_free_vram_bytes} B) below dense TP={tp} lane min ({min_required} B)"
                ));
            }
        } else if plan.enabled && model_cfg.family == ModelFamily::Qwen4Moe {
            let tp = config.tp_size.max(1);
            plan.estimated_vram_reserve_bytes =
                estimate_qwen4_lane_reserve_bytes(config, model_cfg, plan.chunk_full);
            let min_required = (plan.estimated_vram_reserve_bytes as u64)
                .saturating_add(MIN_KV_HEADROOM_BYTES as u64);
            if post_weights_free_vram_bytes < min_required {
                plan.disable(format!(
                    "free VRAM ({post_weights_free_vram_bytes} B) below Qwen4 TP={tp} lane min ({min_required} B)"
                ));
            } else if config.tp_size == 4 && matches!(model_cfg.hidden_size, 2048 | 2560) {
                // Qwen4/Flash-Next TP4 1-hop HyperConnection kernels launch 64 CTAs at 1 CTA/SM
                // (H=2048) or 80 CTAs at 2 CTAs/SM (H=2560 -> needs >=40 SMs) with an intra-grid
                // barrier, and QSA CoopMerge caps at 128 CTAs at 2 CTAs/SM.
                // Guarantee >= 64 SMs on Main Decode's complementary Green Context partition so
                // captured DFlash2/MTP decode graphs stay 100% simultaneously resident (e.g., 16/64
                // SMs on V100-80SM, 44/64 on A100-108SM, 64/68 on H100-132SM).
                const MIN_QWEN4_HC_MAIN_SMS: i32 = 64;
                let (min_sm, step_sm) =
                    Self::sm_granularity(first_gpu.sm_major, first_gpu.sm_minor);
                let max_lane_raw = plan.full_sms.saturating_sub(MIN_QWEN4_HC_MAIN_SMS);
                let max_lane_aligned = if step_sm > 1 {
                    (max_lane_raw / step_sm) * step_sm
                } else {
                    max_lane_raw
                };
                if max_lane_aligned < min_sm {
                    plan.disable(format!(
                        "insufficient SMs ({}) for 64-SM Qwen4 HC Main Decode + Prefill Lane split",
                        plan.full_sms
                    ));
                } else if max_lane_aligned < MIN_QWEN4_LANE_SMS {
                    // V100-80SM leaves 16 SMs for the lane. 4x V100-SXM2-32GB, Qwen4-35B-A3B +
                    // DFlash2, replayed agent traffic: a cold long prompt's first token went from
                    // p50 7.9 s / p95 21 s (16-SM lane, 512-token chunks) to p50 3.1 s / p95 7.5 s
                    // on the main stream (4096-token chunks, decode yields); streams 380-418 ->
                    // 401-457 tok/s (decode cells -5%..+2%); KV pool 1.64M -> 2.25M tokens (lane
                    // reserve returned, DFlash2 2048 ring on). Prompts under the lane threshold
                    // wait longer (p95 0.2 s -> 2.3 s).
                    // Flash-Next (H=2560) the same way: first token p95 over all requests
                    // 60-103 s -> 16.5-17.3 s, and the pool 299K -> 358K tokens.
                    plan.disable(format!(
                        "{max_lane_aligned} SMs left beside the 64-SM Qwen4 HC Main Decode partition \
                         (< {MIN_QWEN4_LANE_SMS}): main-stream chunked prefill is faster"
                    ));
                } else if plan.restricted_sms > max_lane_aligned {
                    plan.restricted_sms = max_lane_aligned;
                }
            }
        } else if plan.enabled && model_cfg.family == ModelFamily::Mistral5 {
            let tp = config.tp_size.max(1);
            plan.estimated_vram_reserve_bytes =
                crate::mistral5_config::estimate_mistral5_lane_reserve_bytes(
                    config,
                    model_cfg,
                    plan.chunk_full,
                );
            let min_required = (plan.estimated_vram_reserve_bytes as u64)
                .saturating_add(MIN_KV_HEADROOM_BYTES as u64);
            if post_weights_free_vram_bytes < min_required {
                plan.disable(format!(
                    "free VRAM ({post_weights_free_vram_bytes} B) below Mistral5 TP={tp} lane min ({min_required} B)"
                ));
            } else if first_gpu.total_vram_bytes >= 28 * 1024 * 1024 * 1024 {
                // On 32 GiB+ GPUs, halve the inter-chunk lane idle bubble while staying
                // within `estimated_vram_reserve_bytes` (already sized for `chunk_full`).
                plan.chunk_restricted = 2048.min(plan.chunk_full);
            }
        }
        plan
    }

    /// Applies a live `SmPartition::supported` probe result before rank workers allocate KV/GDN.
    pub fn apply_driver_support(&mut self, supported: bool) {
        if !supported && self.enabled {
            self.disable("CUDA 12.5+ Green Context SM partitioning unsupported by host driver");
        }
    }

    /// Marks the plan disabled with an explicit reason and zeroes its VRAM reserve.
    pub fn disable(&mut self, reason: impl Into<String>) {
        self.enabled = false;
        self.estimated_vram_reserve_bytes = 0;
        self.disabled_reason = Some(reason.into());
    }

    /// Single-line human-readable manifest summary.
    pub fn summary_line(&self) -> String {
        if self.enabled {
            format!(
                "enabled ({}/{} SMs restricted, chunk={}/{}, min_prompt={}, reserve={:.0} MiB)",
                self.restricted_sms,
                self.full_sms,
                self.chunk_restricted,
                self.chunk_full,
                self.min_prompt_tokens,
                self.estimated_vram_reserve_bytes as f64 / (1024.0 * 1024.0),
            )
        } else {
            format!(
                "disabled ({})",
                self.disabled_reason.as_deref().unwrap_or("unavailable")
            )
        }
    }
}

/// Estimates per-rank VRAM reserved by `Qwen4PrefillLaneRunner` for `max_chunk_tokens`.
fn estimate_qwen4_lane_reserve_bytes(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    max_chunk_tokens: usize,
) -> usize {
    let tp = config.tp_size.max(1);
    let max_t = max_chunk_tokens.max(1).next_multiple_of(4);
    let h = model_cfg.hidden_size;
    let top_k = model_cfg.num_experts_per_tok.max(1);
    let moe_raw = model_cfg.moe_intermediate_size;
    let moe_inter = moe_raw.max(model_cfg.intermediate_size);
    let moe_inter_local = (moe_inter / tp).max(128);
    let shared_inter_local = model_cfg.shared_expert_intermediate_size / tp;
    let mlp_cols = moe_inter_local.max(shared_inter_local);

    // Matches `Qwen4PrefillLaneRunner` workspace clamp (`[64 MiB, 240 MiB]`).
    let min_moe_ws = max_t
        .saturating_mul(top_k)
        .saturating_mul(moe_inter_local)
        .saturating_mul(2)
        .saturating_add(max_t.saturating_mul(h).saturating_mul(4))
        .saturating_add(8 * 1024 * 1024);
    let full_w2_strip_ws = max_t
        .saturating_mul(top_k)
        .saturating_mul(h.saturating_add(moe_inter_local))
        .saturating_mul(2)
        .saturating_add(8 * 1024 * 1024);
    let gdn_wy_ws = if model_cfg.num_gdn_layers() > 0 {
        let k_h = (model_cfg.linear_num_key_heads / tp).max(1);
        let v_h = (model_cfg.linear_num_value_heads / tp).max(1);
        let k_bytes = k_h.saturating_mul(512);
        let v_bytes = v_h.saturating_mul(1160);
        let per_tok = k_bytes.saturating_add(v_bytes);
        max_t.saturating_mul(per_tok).saturating_add(4096)
    } else {
        0
    };
    let lane_ws = full_w2_strip_ws
        .max(min_moe_ws)
        .max(gdn_wy_ws)
        .clamp(64 * 1024 * 1024, 240 * 1024 * 1024);

    // `Qwen4Scratch` (mHC hyper=4H + hidden/normed/MoE/QKV/attn/QSA/router) + PLE + DFlash2/MTP.
    let local_q_heads = (model_cfg.num_attention_heads / tp).max(1);
    let local_kv_heads = (model_cfg.num_key_value_heads / tp).max(1);
    let q_dim_local = local_q_heads.saturating_mul(model_cfg.head_dim);
    let kv_dim_local = local_kv_heads.saturating_mul(model_cfg.head_dim);
    let (gdn_qkv_local, gdn_v_local) = if model_cfg.num_gdn_layers() > 0 {
        (model_cfg.gdn_qkv_dim() / tp, model_cfg.gdn_v_dim() / tp)
    } else {
        (0, 0)
    };
    let qkv_cols = gdn_qkv_local.max(q_dim_local);
    let z_cols = gdn_v_local.max(q_dim_local);
    // 4H (hidden/normed/moe_out/shared_out) + 12H (3x 4H mHC) + 5H (PLE) + 6H (DFlash2/MTP).
    let core_h_bytes = max_t.saturating_mul(54).saturating_mul(h);
    let attn_mlp_cols = qkv_cols
        .saturating_add(z_cols.saturating_mul(2))
        .saturating_add(kv_dim_local.saturating_mul(2))
        .saturating_add(mlp_cols.saturating_mul(3));
    let attn_mlp_bytes = max_t.saturating_mul(attn_mlp_cols).saturating_mul(2);
    let num_experts = model_cfg.num_experts;
    let router_per_tok = num_experts
        .saturating_mul(2)
        .saturating_add(top_k.saturating_mul(8))
        .saturating_add(4096);
    let router_idx_bytes = max_t.saturating_mul(router_per_tok);
    let has_dcp = tp > 1
        && model_cfg.dcp_enabled
        && model_cfg.num_key_value_heads > 0
        && model_cfg.num_key_value_heads < tp;
    let dcp_bytes = if has_dcp {
        let dcp_size = (tp / model_cfg.num_key_value_heads).max(1);
        let q_slice = max_t.saturating_mul(q_dim_local).saturating_mul(2);
        q_slice.saturating_mul(tp.saturating_add(dcp_size.saturating_mul(2)))
    } else {
        0
    };
    let hc_peer_bytes = if tp == 4 && (h == 2048 || h == 2560) {
        // `HcPeerPool` allocates 4 banks of `[padded_max_rows, H]` FP16.
        max_t.min(8192).saturating_mul(h).saturating_mul(8)
    } else {
        0
    };
    let lane_acts = core_h_bytes
        .saturating_add(attn_mlp_bytes)
        .saturating_add(router_idx_bytes)
        .saturating_add(dcp_bytes)
        .saturating_add(hc_peer_bytes)
        .saturating_add(16 * 1024 * 1024);
    let lane_scratch = LANE_ACTIVATION_SCRATCH_BYTES.max(lane_ws.saturating_add(lane_acts));
    let comm_bytes = if tp > 1 { LANE_COMM_STAGING_BYTES } else { 0 };
    lane_scratch
        .saturating_add(comm_bytes)
        .saturating_add(LANE_CUBLAS_HANDLE_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn v100_80sm_48_32_partition_and_defaults() {
        let plan = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, true, 8, true);
        assert!(plan.enabled);
        assert_eq!(plan.disabled_reason, None);
        assert_eq!(plan.restricted_sms, 48);
        assert_eq!(plan.decode_reserved_sms(), 32);
        assert_eq!(plan.full_sms, 80);
        assert_eq!(plan.min_prompt_tokens, 2048);
        assert_eq!(plan.chunk_restricted, 1024);
        assert_eq!(plan.chunk_full, 2048);
        assert_eq!(plan.max_concurrent_jobs, 4);
        assert_eq!(
            plan.estimated_vram_reserve_bytes,
            LANE_ACTIVATION_SCRATCH_BYTES + LANE_COMM_STAGING_BYTES + LANE_CUBLAS_HANDLE_BYTES
        );
        assert!(!plan.should_offload(2047));
        assert!(plan.should_offload(2048));
    }

    #[test]
    fn arch_granularity_rounding_sm80_and_sm90() {
        let a100 = PrefillLanePlan::resolve(108, 8, 0, 16 * GIB, 1, false, 4, true);
        assert!(a100.enabled && a100.restricted_sms == 64 && a100.decode_reserved_sms() == 44);
        assert_eq!(
            a100.estimated_vram_reserve_bytes,
            LANE_ACTIVATION_SCRATCH_BYTES + LANE_CUBLAS_HANDLE_BYTES
        );
        let h100 = PrefillLanePlan::resolve(132, 9, 0, 32 * GIB, 4, true, 4, true);
        assert!(h100.enabled && h100.restricted_sms == 80 && h100.decode_reserved_sms() == 52);
    }

    #[test]
    fn auto_disables_on_low_vram() {
        let reserve = (LANE_ACTIVATION_SCRATCH_BYTES
            + LANE_COMM_STAGING_BYTES
            + LANE_CUBLAS_HANDLE_BYTES) as u64;
        let low = PrefillLanePlan::resolve(80, 7, 0, reserve + 2 * GIB - 1, 4, true, 4, true);
        assert!(!low.enabled);
        assert!(
            low.disabled_reason
                .as_deref()
                .is_some_and(|r| r.contains("free VRAM"))
        );
        let exact = PrefillLanePlan::resolve(80, 7, 0, reserve + 2 * GIB, 4, true, 4, true);
        assert!(exact.enabled && exact.disabled_reason.is_none());
    }

    #[test]
    fn auto_disables_on_driver_concurrency_and_p2p() {
        let no_drv = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, true, 4, false);
        assert!(!no_drv.enabled);
        assert!(
            no_drv
                .disabled_reason
                .as_deref()
                .is_some_and(|r| r.contains("Green Context"))
        );
        let c1 = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, true, 1, true);
        assert!(!c1.enabled);
        assert!(
            c1.disabled_reason
                .as_deref()
                .is_some_and(|r| r.contains("max_concurrency"))
        );
        let no_p2p = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, false, 4, true);
        assert!(!no_p2p.enabled);
        assert!(
            no_p2p
                .disabled_reason
                .as_deref()
                .is_some_and(|r| r.contains("NVLink P2P"))
        );
    }

    #[test]
    fn tier_selection_and_budgets() {
        let plan = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, true, 8, true);
        assert_eq!(plan.select_tier(0), PrefillLaneTier::Full);
        assert_eq!(plan.select_tier(1), PrefillLaneTier::Restricted);
        assert_eq!(plan.chunk_size_for_tier(PrefillLaneTier::Full), 2048);
        assert_eq!(plan.chunk_size_for_tier(PrefillLaneTier::Restricted), 1024);
        assert_eq!(plan.sms_for_tier(PrefillLaneTier::Full), 80);
        assert_eq!(plan.sms_for_tier(PrefillLaneTier::Restricted), 48);
    }

    #[test]
    fn qwen4_tp4_reserves_64_main_sms_for_hc_1hop_residency() {
        let cfg = EngineConfig {
            tp_size: 4,
            max_concurrency: 16,
            ..EngineConfig::default()
        };
        let gpu = DeviceInfo {
            device_id: 0,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * GIB,
            free_vram_bytes: 20 * GIB,
            nvlink_peers_mask: 0b1110,
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".into(),
        };
        let qwen4_cfg = ModelConfig::from_json_value(&serde_json::json!({
            "architectures": ["Qwen4MoeForCausalLM"],
            "model_type": "qwen4_moe",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 512,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "num_experts": 256,
            "num_experts_per_tok": 8
        }))
        .expect("qwen4 config");
        // V100-80SM: 64 SMs for HC Main Decode leave 16 for the lane, below the useful minimum.
        let v100 = PrefillLanePlan::resolve_for_plan(&cfg, &gpu, &qwen4_cfg, true, 12 * GIB);
        assert!(!v100.enabled);
        let reason = v100.disabled_reason.as_deref().unwrap_or_default();
        assert!(reason.contains("main-stream chunked prefill"));
        assert_eq!(v100.estimated_vram_reserve_bytes, 0);

        // A100-108SM keeps the lane (44 SMs) beside the 64-SM Main Decode partition.
        let a100 = DeviceInfo {
            sm_major: 8,
            sm_count: 108,
            total_vram_bytes: 40 * GIB,
            name: "A100-SXM4-40GB".into(),
            ..gpu
        };
        let plan = PrefillLanePlan::resolve_for_plan(&cfg, &a100, &qwen4_cfg, true, 12 * GIB);
        assert!(plan.enabled);
        assert_eq!(plan.restricted_sms, 44);
        assert_eq!(plan.decode_reserved_sms(), 64);
        assert_eq!(plan.chunk_restricted, 1024);
        assert_eq!(plan.chunk_full, 4096);
        assert!(
            plan.estimated_vram_reserve_bytes > 750 * 1024 * 1024,
            "expected Qwen4 4096 lane reserve > 750 MiB, got {} MiB",
            plan.estimated_vram_reserve_bytes / (1024 * 1024)
        );

        // Tighter VRAM (< 12 GiB) stays at chunk_full = 2048 with lower reserve.
        let tight = PrefillLanePlan::resolve_for_plan(&cfg, &a100, &qwen4_cfg, true, 8 * GIB);
        assert!(tight.enabled);
        assert_eq!(tight.chunk_full, 2048);
        assert_eq!(tight.chunk_restricted, 1024);
        assert!(tight.estimated_vram_reserve_bytes < plan.estimated_vram_reserve_bytes);
        assert!(tight.estimated_vram_reserve_bytes > 400 * 1024 * 1024);

        // Explicit `prefill_chunk = 2048` caps `chunk_full` even on spacious 32 GiB GPUs.
        let cfg_cap = EngineConfig {
            prefill_chunk: 2048,
            ..cfg
        };
        let capped = PrefillLanePlan::resolve_for_plan(&cfg_cap, &a100, &qwen4_cfg, true, 20 * GIB);
        assert!(capped.enabled);
        assert_eq!(capped.chunk_full, 2048);
    }

    #[test]
    fn qwen35_dense_tp1_tp2_scales_lane_scratch_reserve() {
        let gpu = DeviceInfo {
            device_id: 0,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * GIB,
            free_vram_bytes: 28 * GIB,
            nvlink_peers_mask: 0b1110,
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".into(),
        };
        let mut layer_types = Vec::with_capacity(64);
        for i in 0..64 {
            layer_types.push(if (i + 1) % 4 == 0 {
                "full_attention"
            } else {
                "linear_attention"
            });
        }
        let q27_cfg = ModelConfig::from_json_value(&serde_json::json!({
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
                "layer_types": layer_types,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 48,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128
            }
        }))
        .expect("qwen35 27b config");
        let cfg_tp4 = EngineConfig {
            tp_size: 4,
            max_concurrency: 16,
            ..EngineConfig::default()
        };
        // 4x16GB V100 (~7.65 GiB post-weight free): MUST keep chunk_full = 2048 for KV budget.
        let free_16gb = 7 * GIB + 665 * 1024 * 1024;
        let plan_16gb =
            PrefillLanePlan::resolve_for_plan(&cfg_tp4, &gpu, &q27_cfg, true, free_16gb);
        assert!(plan_16gb.enabled);
        assert_eq!(plan_16gb.chunk_full, 2048);
        assert_eq!(plan_16gb.chunk_restricted, 1024);
        assert_eq!(plan_16gb.max_concurrent_jobs, 4);
        assert!(plan_16gb.estimated_vram_reserve_bytes < 512 * 1024 * 1024);

        // 4x32GB V100 (~22 GiB post-weight free): unlocks chunk_full = 4096 with scaled reserve.
        let plan_32gb = PrefillLanePlan::resolve_for_plan(&cfg_tp4, &gpu, &q27_cfg, true, 22 * GIB);
        assert!(plan_32gb.enabled);
        assert_eq!(plan_32gb.chunk_full, 4096);
        assert_eq!(plan_32gb.chunk_restricted, 2048);
        assert_eq!(plan_32gb.max_concurrent_jobs, 8);
        assert!(plan_32gb.estimated_vram_reserve_bytes > 600 * 1024 * 1024);

        let cfg_tp2 = EngineConfig {
            tp_size: 2,
            max_concurrency: 8,
            ..EngineConfig::default()
        };
        let plan_tp2 = PrefillLanePlan::resolve_for_plan(&cfg_tp2, &gpu, &q27_cfg, true, 12 * GIB);
        assert!(plan_tp2.enabled);
        assert_eq!(plan_tp2.chunk_full, 4096);
        assert!(
            plan_tp2.estimated_vram_reserve_bytes > 500 * 1024 * 1024,
            "expected TP=2 27B lane reserve > 500 MiB, got {} MiB",
            plan_tp2.estimated_vram_reserve_bytes / (1024 * 1024)
        );
        let cfg_tp1 = EngineConfig {
            tp_size: 1,
            max_concurrency: 8,
            ..EngineConfig::default()
        };
        let plan_tp1 = PrefillLanePlan::resolve_for_plan(&cfg_tp1, &gpu, &q27_cfg, true, 12 * GIB);
        assert!(plan_tp1.enabled);
        assert_eq!(plan_tp1.chunk_full, 4096);
        assert!(
            plan_tp1.estimated_vram_reserve_bytes > 900 * 1024 * 1024,
            "expected TP=1 27B lane reserve > 900 MiB, got {} MiB",
            plan_tp1.estimated_vram_reserve_bytes / (1024 * 1024)
        );
        // Tight single-GPU free VRAM disables the lane instead of OOMing.
        let tight_tp1 =
            PrefillLanePlan::resolve_for_plan(&cfg_tp1, &gpu, &q27_cfg, true, 2500 * 1024 * 1024);
        assert!(!tight_tp1.enabled);
    }

    #[test]
    fn flash_next_48l_32gb_v100_prefills_on_the_main_stream() {
        let cfg = EngineConfig {
            tp_size: 4,
            max_concurrency: 16,
            ..EngineConfig::default()
        };
        let gpu_32gb = DeviceInfo {
            device_id: 0,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * GIB,
            free_vram_bytes: 31 * GIB,
            nvlink_peers_mask: 0b1110,
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".into(),
        };
        let flash_cfg = ModelConfig::from_json_value(&serde_json::json!({
            "architectures": ["Qwen4ExpForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "vocab_size": 248320,
            "hidden_size": 2560,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "num_hidden_layers": 48,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "num_experts": 512,
            "num_experts_per_tok": 10
        }))
        .expect("flash-next config");
        let plan = PrefillLanePlan::resolve_for_plan(&cfg, &gpu_32gb, &flash_cfg, true, 6 * GIB);
        // V100-80SM leaves 16 SMs beside the 64-SM HC Main Decode partition: no lane.
        assert!(!plan.enabled);
        let reason = plan.disabled_reason.as_deref().unwrap_or_default();
        assert!(reason.contains("main-stream chunked prefill"));
        assert_eq!(plan.estimated_vram_reserve_bytes, 0);
    }
}
