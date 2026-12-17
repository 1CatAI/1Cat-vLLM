// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unified Acceleration Path Management Center.
//
// Deterministically resolves all 5 orthogonal SM70 acceleration axes from
// `EngineConfig`, probed `DeviceInfo`, and `ModelConfig`, emitting an auditable
// `AccelerationProfile` with explicit reasons for every active path or fallback.

use std::fmt;

use onecat_ops::DeviceInfo;
use serde::{Deserialize, Serialize};

use crate::config::EngineConfig;
use crate::interconnect::{CommBackendMode, InterconnectProfile};
use crate::model_config::{ModelConfig, ModelFamily, QuantScheme};

#[path = "accel_spec.rs"]
mod accel_spec;

pub use accel_spec::pack_has_dflash2;
pub(crate) use accel_spec::{OnecwPackProbe, probe_onecw_pack, spec_dynamic_active};

macro_rules! impl_display_from_as_str {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl fmt::Display for $ty {
                fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                    f.write_str(self.as_str())
                }
            }
        )+
    };
}

/// Audited resolution decision for one acceleration axis.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccelDecision<T> {
    pub policy: T,
    pub active: bool,
    pub reason: String,
}

impl<T> AccelDecision<T> {
    pub fn active(policy: T, reason: impl Into<String>) -> Self {
        Self {
            policy,
            active: true,
            reason: reason.into(),
        }
    }

    pub fn fallback(policy: T, reason: impl Into<String>) -> Self {
        Self {
            policy,
            active: false,
            reason: reason.into(),
        }
    }
}

/// Axis 1: Dense / linear projection GEMM acceleration policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GemmAccelPolicy {
    Nvfp4Qpn2DirectPush,
    Fp8Qpn8,
    Wna16QpnHmma,
    GgufDp4a,
    Fp16M8,
    CuBlasLt,
}

impl GemmAccelPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nvfp4Qpn2DirectPush => "nvfp4_qpn2_direct_push",
            Self::Fp8Qpn8 => "fp8_qpn8",
            Self::Wna16QpnHmma => "wna16_qpn_hmma",
            Self::GgufDp4a => "gguf_dp4a",
            Self::Fp16M8 => "fp16_m8",
            Self::CuBlasLt => "cublaslt",
        }
    }
}

/// Axis 2: Mixture-of-Experts fused kernel acceleration policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MoeAccelPolicy {
    SkinnyFp8Qpn8Hcx,
    SkinnyNvfp4Qpn2Hcx,
    Mxfp4QpnOverlap,
    MoeWna16Hmma,
    MoeGgufDp4a,
    FusedFp8,
    FusedNvfp4,
    None,
}

impl MoeAccelPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SkinnyFp8Qpn8Hcx => "skinny_fp8_qpn8_hcx",
            Self::SkinnyNvfp4Qpn2Hcx => "skinny_nvfp4_qpn2_hcx",
            Self::Mxfp4QpnOverlap => "mxfp4_qpn_overlap",
            Self::MoeWna16Hmma => "moe_wna16_hmma",
            Self::MoeGgufDp4a => "moe_gguf_dp4a",
            Self::FusedFp8 => "fused_fp8",
            Self::FusedNvfp4 => "fused_nvfp4",
            Self::None => "none",
        }
    }
}

/// Axis 3a: LM-Head projection & quantized vocabulary screening policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LmHeadAccelPolicy {
    BoundedW8A8,
    HotVocabQpn4,
    FullVocabQpnSelector,
    FullVocabQpn,
    HotVocabNvfp4,
    Fp8LmHead,
    Fp16Sharded,
}

impl LmHeadAccelPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BoundedW8A8 => "bounded_w8a8",
            Self::HotVocabQpn4 => "hot_vocab_qpn4",
            Self::FullVocabQpnSelector => "full_vocab_qpn_selector",
            Self::FullVocabQpn => "full_vocab_qpn",
            Self::HotVocabNvfp4 => "hot_vocab_nvfp4",
            Self::Fp8LmHead => "fp8_lm_head",
            Self::Fp16Sharded => "fp16_sharded",
        }
    }
}

/// Axis 3b: Distributed greedy Top-1 argmax / logits reduction policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LmHeadTop1Policy {
    P2pLl1HopTop1x,
    DeviceArgmax,
    ExactLogits,
}

impl LmHeadTop1Policy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::P2pLl1HopTop1x => "p2p_ll_1hop_top1x",
            Self::DeviceArgmax => "device_argmax",
            Self::ExactLogits => "exact_logits",
        }
    }
}

/// Axis 4: Intra-node / cross-rank TP communication acceleration policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommAccelPolicy {
    DirectPushArRmsNorm,
    P2pLl1Rtt,
    PcieSwitchP2p,
    PcieHostMappedLl,
    NcclRing,
    SingleGpu,
}

impl CommAccelPolicy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DirectPushArRmsNorm => "direct_push_ar_rmsnorm",
            Self::P2pLl1Rtt => "p2p_ll_1rtt",
            Self::PcieSwitchP2p => "pcie_switch_p2p",
            Self::PcieHostMappedLl => "pcie_host_mapped_ll",
            Self::NcclRing => "nccl_ring",
            Self::SingleGpu => "single_gpu",
        }
    }
}

/// Axis 5: Speculative decoding acceleration policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecAccelPolicy {
    MtpAutoregressive,
    DFlash2Parallel,
    DSparkMarkov,
    NgramLookup,
    None,
}

impl SpecAccelPolicy {
    /// Stable method identifiers for the Studio status API.
    pub fn method(self) -> Option<&'static str> {
        match self {
            Self::MtpAutoregressive => Some("mtp"),
            Self::DFlash2Parallel => Some("dflash2"),
            Self::DSparkMarkov => Some("dspark"),
            Self::NgramLookup => Some("ngram"),
            Self::None => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::MtpAutoregressive => "mtp_autoregressive",
            Self::DFlash2Parallel => "dflash2_parallel",
            Self::DSparkMarkov => "dspark_markov",
            Self::NgramLookup => "ngram_lookup",
            Self::None => "none",
        }
    }
}

impl_display_from_as_str!(
    GemmAccelPolicy,
    MoeAccelPolicy,
    LmHeadAccelPolicy,
    LmHeadTop1Policy,
    CommAccelPolicy,
    SpecAccelPolicy,
);

/// Complete resolved acceleration profile across all 5 orthogonal axes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccelerationProfile {
    pub gemm: AccelDecision<GemmAccelPolicy>,
    pub moe: AccelDecision<MoeAccelPolicy>,
    pub lm_head: AccelDecision<LmHeadAccelPolicy>,
    pub lm_head_top1: AccelDecision<LmHeadTop1Policy>,
    pub comm: AccelDecision<CommAccelPolicy>,
    pub spec: AccelDecision<SpecAccelPolicy>,
    /// Effective speculative draft steps requested for the resolved `spec` policy (0 if inactive).
    pub spec_draft_steps: usize,
}

impl AccelerationProfile {
    /// Formats a compact, auditable Acceleration Matrix table for `onecat plan` and boot logs.
    pub fn format_matrix(&self) -> String {
        let tag = |active: bool| if active { "ACTIVE  " } else { "FALLBACK" };
        format!(
            "--- SM70 Acceleration Matrix ---\n\
             [A1] GEMM      : {:<24} [{}] ({})\n\
             [A2] MoE       : {:<24} [{}] ({})\n\
             [A3] LM-Head   : {:<24} [{}] ({})\n\
             [A3] Top1      : {:<24} [{}] ({})\n\
             [A4] Comm      : {:<24} [{}] ({})\n\
             [A5] Spec      : {:<24} [{}] ({})",
            self.gemm.policy.as_str(),
            tag(self.gemm.active),
            self.gemm.reason,
            self.moe.policy.as_str(),
            tag(self.moe.active),
            self.moe.reason,
            self.lm_head.policy.as_str(),
            tag(self.lm_head.active),
            self.lm_head.reason,
            self.lm_head_top1.policy.as_str(),
            tag(self.lm_head_top1.active),
            self.lm_head_top1.reason,
            self.comm.policy.as_str(),
            tag(self.comm.active),
            self.comm.reason,
            self.spec.policy.as_str(),
            tag(self.spec.active),
            self.spec.reason,
        )
    }
}

impl fmt::Display for AccelerationProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.format_matrix())
    }
}

/// Deterministic resolver for `AccelerationProfile`.
pub struct AccelerationRegistry;

struct AccelContext {
    is_sm70: bool,
    effective_comm: CommBackendMode,
    has_p2p_ll: bool,
    is_tp4_nvlink: bool,
    is_tp2_or_4_nvlink: bool,
    is_llama_qwen: bool,
    vocab_sharded: bool,
    vocab_owned: bool,
}

impl AccelerationRegistry {
    /// Resolves every acceleration axis deterministically from typed config, hardware probe, and model metadata.
    pub fn resolve(
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
    ) -> AccelerationProfile {
        let ids = config.resolved_devices();
        let hw: Vec<&DeviceInfo> = ids
            .iter()
            .filter_map(|&id| hw_infos.iter().find(|h| h.device_id == id))
            .collect();
        let ic = InterconnectProfile::resolve(&hw, &ids, CommBackendMode::Auto).unwrap_or_default();
        Self::resolve_with_interconnect(config, hw_infos, model_cfg, &ic)
    }

    /// Resolves every acceleration axis using an explicit `InterconnectProfile`.
    pub fn resolve_with_interconnect(
        config: &EngineConfig,
        hw_infos: &[DeviceInfo],
        model_cfg: &ModelConfig,
        interconnect: &InterconnectProfile,
    ) -> AccelerationProfile {
        let ids = config.resolved_devices();
        let hw: Vec<&DeviceInfo> = ids
            .iter()
            .filter_map(|&id| hw_infos.iter().find(|h| h.device_id == id))
            .collect();
        let is_sm70 = !hw.is_empty() && hw.iter().all(|h| h.sm_major == 7 && h.sm_minor == 0);
        let nvl = config.tp_size <= 1 || interconnect.is_nvlink_active();
        let vocab_sharded = config.tp_size > 1
            && !model_cfg.tie_word_embeddings
            && model_cfg.vocab_size > 0
            && model_cfg.vocab_size.is_multiple_of(config.tp_size);
        let vocab_owned = vocab_sharded || (config.tp_size == 1 && model_cfg.vocab_size > 0);
        let ctx = AccelContext {
            is_sm70,
            effective_comm: interconnect.effective_mode,
            has_p2p_ll: interconnect.has_p2p_ll(),
            is_tp4_nvlink: is_sm70 && config.tp_size == 4 && nvl,
            is_tp2_or_4_nvlink: is_sm70 && (config.tp_size == 2 || config.tp_size == 4) && nvl,
            is_llama_qwen: model_cfg.family == ModelFamily::Qwen35Dense
                && model_cfg.num_gdn_layers() == 0,
            vocab_sharded,
            vocab_owned,
        };

        let drafter = accel_spec::resolve_drafter_presence(config, model_cfg);
        let gemm = resolve_gemm(config, model_cfg, &ctx);
        let moe = resolve_moe(model_cfg, &ctx);
        let (spec, spec_draft_steps) =
            accel_spec::resolve_spec(config, model_cfg, ctx.is_llama_qwen, drafter);
        let lm_head = resolve_lm_head(
            config,
            model_cfg,
            &ctx,
            spec.policy,
            spec.active,
            drafter.has_dflash2_selector,
        );
        let lm_head_top1 = resolve_lm_head_top1(config, &ctx);
        let comm = resolve_comm(config, model_cfg, &ctx);

        AccelerationProfile {
            gemm,
            moe,
            lm_head,
            lm_head_top1,
            comm,
            spec,
            spec_draft_steps,
        }
    }
}

fn resolve_gemm(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    ctx: &AccelContext,
) -> AccelDecision<GemmAccelPolicy> {
    if !ctx.is_sm70 {
        return AccelDecision::fallback(
            GemmAccelPolicy::CuBlasLt,
            "non-SM70 GPU or unprobed hardware; falling back to cuBLASLt FP16",
        );
    }
    match model_cfg.quant_scheme {
        QuantScheme::Nvfp4 if config.repack_qpn2_on_load => {
            let reason = if ctx.is_tp2_or_4_nvlink {
                format!(
                    "SM70 NVFP4 QPN2 decode + TP{} DirectPush epilogue + cuBLASLt prefill",
                    config.tp_size
                )
            } else {
                "SM70 NVFP4 QPN2 decode + cuBLASLt prefill (no TP2/4 NVLink DirectPush)".to_string()
            };
            AccelDecision::active(GemmAccelPolicy::Nvfp4Qpn2DirectPush, reason)
        }
        QuantScheme::Nvfp4 => AccelDecision::fallback(
            GemmAccelPolicy::CuBlasLt,
            "repack_qpn2_on_load=false; raw NVFP4 / cuBLASLt fallback",
        ),
        QuantScheme::Fp8Block => AccelDecision::active(
            GemmAccelPolicy::Fp8Qpn8,
            "SM70 FP8 block-128 QPN8 decode GEMM + cuBLASLt FP16 prefill",
        ),
        QuantScheme::Mxfp4 => AccelDecision::active(
            GemmAccelPolicy::Fp8Qpn8,
            "SM70 MXFP4 model: FP8 QPN8 for dense MLA/shared projections + cuBLASLt prefill",
        ),
        QuantScheme::Awq | QuantScheme::Gptq | QuantScheme::W4A16 | QuantScheme::W8A16 => {
            if config.repack_qpn2_on_load {
                AccelDecision::active(
                    GemmAccelPolicy::Wna16QpnHmma,
                    format!(
                        "SM70 WNA16 ({}) QPN HMMA884 decode + cuBLASLt FP16 prefill",
                        model_cfg.quant_scheme.as_str()
                    ),
                )
            } else {
                AccelDecision::fallback(
                    GemmAccelPolicy::CuBlasLt,
                    format!(
                        "repack_qpn2_on_load=false for {}; row-major / cuBLASLt fallback",
                        model_cfg.quant_scheme.as_str()
                    ),
                )
            }
        }
        QuantScheme::GgufNative => AccelDecision::active(
            GemmAccelPolicy::GgufDp4a,
            "SM70 native 15-format GGUF __dp4a decode + cuBLASLt FP16 prefill",
        ),
        QuantScheme::Fp16 if model_cfg.hidden_size.is_multiple_of(64) => AccelDecision::active(
            GemmAccelPolicy::Fp16M8,
            "SM70 HMMA884 FP16 M<=8 decode GEMM + cuBLASLt FP16 prefill",
        ),
        QuantScheme::Fp16 => AccelDecision::fallback(
            GemmAccelPolicy::CuBlasLt,
            format!(
                "hidden_size={} not multiple of 64; using cuBLASLt FP16",
                model_cfg.hidden_size
            ),
        ),
    }
}

fn resolve_moe(model_cfg: &ModelConfig, ctx: &AccelContext) -> AccelDecision<MoeAccelPolicy> {
    if model_cfg.num_experts == 0 {
        return AccelDecision::fallback(MoeAccelPolicy::None, "dense model (num_experts=0)");
    }
    if !ctx.is_sm70 {
        return AccelDecision::fallback(
            MoeAccelPolicy::None,
            "non-SM70 GPU; SM70 fused MoE fast paths disabled",
        );
    }
    let (e, k) = (model_cfg.num_experts, model_cfg.num_experts_per_tok);
    match (model_cfg.family, model_cfg.quant_scheme) {
        (ModelFamily::Qwen4Moe, QuantScheme::Fp8Block) if ctx.is_tp4_nvlink => {
            AccelDecision::active(
                MoeAccelPolicy::SkinnyFp8Qpn8Hcx,
                format!("SM70 TP4 NVLink skinny FP8 QPN8 MoE ({e}E top-{k}) + 1-hop HCX AR"),
            )
        }
        (ModelFamily::Qwen4Moe, QuantScheme::Nvfp4) if ctx.is_tp4_nvlink => AccelDecision::active(
            MoeAccelPolicy::SkinnyNvfp4Qpn2Hcx,
            format!(
                "SM70 TP4 NVLink skinny NVFP4 QPN2/VEC4 decode MoE ({e}E top-{k}) + 1-hop HCX AR; grouped NVFP4 prefill"
            ),
        ),
        (_, QuantScheme::Nvfp4) => AccelDecision::active(
            MoeAccelPolicy::FusedNvfp4,
            format!("SM70 fused NVFP4 QPN2/VEC4 MoE ({e}E top-{k}; HCX requires TP4 NVLink Qwen4)"),
        ),
        (_, QuantScheme::Mxfp4) => AccelDecision::active(
            MoeAccelPolicy::Mxfp4QpnOverlap,
            format!("SM70 MXFP4 UE8M0 QPN MoE ({e}E top-{k}) + overlapped FP8 shared expert"),
        ),
        (_, QuantScheme::Fp8Block) => AccelDecision::active(
            MoeAccelPolicy::FusedFp8,
            format!("SM70 fused FP8 block-128 MoE ({e}E top-{k}; HCX requires TP4 NVLink Qwen4)"),
        ),
        (_, QuantScheme::Awq | QuantScheme::Gptq | QuantScheme::W4A16 | QuantScheme::W8A16) => {
            AccelDecision::active(
                MoeAccelPolicy::MoeWna16Hmma,
                format!(
                    "SM70 fused WNA16 ({}) HMMA MoE ({e}E top-{k})",
                    model_cfg.quant_scheme.as_str()
                ),
            )
        }
        (_, QuantScheme::GgufNative) => AccelDecision::active(
            MoeAccelPolicy::MoeGgufDp4a,
            format!("SM70 fused native GGUF __dp4a MoE ({e}E top-{k})"),
        ),
        _ => AccelDecision::fallback(
            MoeAccelPolicy::None,
            format!(
                "standard FP16 MoE fallback for quant={}",
                model_cfg.quant_scheme.as_str()
            ),
        ),
    }
}

fn spec_draft_label(spec_policy: SpecAccelPolicy) -> &'static str {
    match spec_policy {
        SpecAccelPolicy::DFlash2Parallel => "DFlash2",
        SpecAccelPolicy::MtpAutoregressive => "MTP",
        _ => "speculative",
    }
}

fn resolve_lm_head(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    ctx: &AccelContext,
    spec_policy: SpecAccelPolicy,
    spec_active: bool,
    has_dflash2_selector: bool,
) -> AccelDecision<LmHeadAccelPolicy> {
    if !ctx.is_sm70 {
        return AccelDecision::fallback(
            LmHeadAccelPolicy::Fp16Sharded,
            "non-SM70 GPU; using standard FP16 LM head",
        );
    }
    let draft_label = spec_draft_label(spec_policy);
    match model_cfg.family {
        ModelFamily::Qwen35Dense if !ctx.is_llama_qwen => {
            if ctx.vocab_owned
                && spec_active
                && matches!(
                    spec_policy,
                    SpecAccelPolicy::MtpAutoregressive | SpecAccelPolicy::DFlash2Parallel
                )
                && model_cfg.hidden_size.is_multiple_of(512)
            {
                AccelDecision::active(
                    LmHeadAccelPolicy::BoundedW8A8,
                    format!(
                        "lossless W8A8 __dp4a bounded Target Verify + HotVocab NVFP4 QPN2 {draft_label} draft"
                    ),
                )
            } else if ctx.vocab_owned && spec_active && model_cfg.hidden_size.is_multiple_of(16) {
                let reason = if config.tp_size == 1 {
                    format!(
                        "HotVocab NVFP4 QPN2 {draft_label} draft head + exact FP16 full-vocab target verify"
                    )
                } else {
                    format!(
                        "HotVocab NVFP4 QPN2 {draft_label} draft head + exact FP16 vocab-sharded target verify"
                    )
                };
                AccelDecision::active(LmHeadAccelPolicy::HotVocabNvfp4, reason)
            } else if ctx.vocab_sharded {
                AccelDecision::active(
                    LmHeadAccelPolicy::Fp16Sharded,
                    format!("vocab-sharded FP16 LM head across TP{}", config.tp_size),
                )
            } else {
                AccelDecision::fallback(
                    LmHeadAccelPolicy::Fp16Sharded,
                    "single-GPU or tied/replicated FP16 LM head",
                )
            }
        }
        ModelFamily::Qwen4Moe => {
            if ctx.vocab_owned
                && spec_active
                && matches!(
                    spec_policy,
                    SpecAccelPolicy::DFlash2Parallel | SpecAccelPolicy::MtpAutoregressive
                )
                && model_cfg.hidden_size > 0
                && model_cfg.hidden_size.is_multiple_of(128)
                && model_cfg.vocab_size.is_multiple_of(32)
            {
                let (policy, draft_desc) = if spec_policy == SpecAccelPolicy::DFlash2Parallel {
                    if has_dflash2_selector {
                        (
                            LmHeadAccelPolicy::FullVocabQpnSelector,
                            format!(
                                "full-vocab QPN4/QPN8 Top-K + CandidateSelector {draft_label} draft"
                            ),
                        )
                    } else {
                        (
                            LmHeadAccelPolicy::FullVocabQpn,
                            format!(
                                "full-vocab QPN4/QPN8 greedy {draft_label} draft (no CandidateSelector weights)"
                            ),
                        )
                    }
                } else {
                    (
                        LmHeadAccelPolicy::FullVocabQpn,
                        format!("full-vocab QPN4/QPN8 {draft_label} draft"),
                    )
                };
                let reason = if config.tp_size == 1 {
                    format!("{draft_desc} + lossless QPN4/QPN8-FP16-certify target head (TP1)")
                } else {
                    format!(
                        "{draft_desc} (vocab-sharded TP{}) + lossless QPN8-FP16-certify target head",
                        config.tp_size
                    )
                };
                AccelDecision::active(policy, reason)
            } else if ctx.vocab_owned {
                let reason = if config.tp_size == 1 {
                    "single-GPU FP16 HMMA884 + QPN8-certify LM head"
                } else {
                    "vocab-sharded FP16 HMMA884 + QPN8-certify LM head"
                };
                AccelDecision::active(LmHeadAccelPolicy::Fp16Sharded, reason)
            } else {
                AccelDecision::fallback(LmHeadAccelPolicy::Fp16Sharded, "replicated FP16 LM head")
            }
        }
        ModelFamily::DeepseekV41 => {
            if ctx.vocab_sharded {
                AccelDecision::active(
                    LmHeadAccelPolicy::Fp16Sharded,
                    format!(
                        "Stage-{} vocab-sharded FP16 HMMA884 (M<=32) LM head across TP{}",
                        config.pp_size.saturating_sub(1),
                        config.tp_size
                    ),
                )
            } else {
                AccelDecision::fallback(
                    LmHeadAccelPolicy::Fp16Sharded,
                    "single-GPU or replicated FP16 LM head on final stage",
                )
            }
        }
        ModelFamily::Inkling2 | ModelFamily::Qwen35Dense | ModelFamily::Gemma4 => {
            if model_cfg.quant_scheme == QuantScheme::Fp8Block && !model_cfg.tie_word_embeddings {
                AccelDecision::active(
                    LmHeadAccelPolicy::Fp8LmHead,
                    "FP8-capable linear LM head dispatch (vocab-parallel when TP-sharded)",
                )
            } else if ctx.vocab_sharded {
                AccelDecision::active(
                    LmHeadAccelPolicy::Fp16Sharded,
                    format!(
                        "vocab-sharded FP16/linear LM head across TP{}",
                        config.tp_size
                    ),
                )
            } else {
                AccelDecision::fallback(
                    LmHeadAccelPolicy::Fp16Sharded,
                    "tied or rank-0 replicated FP16/linear LM head",
                )
            }
        }
    }
}

fn resolve_lm_head_top1(
    config: &EngineConfig,
    ctx: &AccelContext,
) -> AccelDecision<LmHeadTop1Policy> {
    if ctx.is_tp4_nvlink && ctx.vocab_sharded {
        AccelDecision::active(
            LmHeadTop1Policy::P2pLl1HopTop1x,
            "1-hop NVLink P2P-LL TP4 top1x argmax (~2.5 us, lowest-ID tie-break)",
        )
    } else if ctx.is_sm70
        && (config.tp_size == 2 || config.tp_size == 4)
        && ctx.has_p2p_ll
        && ctx.vocab_sharded
    {
        AccelDecision::active(
            LmHeadTop1Policy::P2pLl1HopTop1x,
            format!(
                "P2P-LL top1x argmax across TP{} vocab-sharded ranks ({})",
                config.tp_size,
                ctx.effective_comm.as_str()
            ),
        )
    } else if ctx.vocab_sharded || config.tp_size == 1 {
        let reason = if config.tp_size == 1 {
            "single-GPU device argmax over local logits".to_string()
        } else {
            format!(
                "TP{} local_argmax + AllGather + reduce_local_argmax (no TP2/4 NVLink P2P-LL)",
                config.tp_size
            )
        };
        AccelDecision::active(LmHeadTop1Policy::DeviceArgmax, reason)
    } else {
        AccelDecision::fallback(
            LmHeadTop1Policy::ExactLogits,
            "replicated rank-0 exact FP16 logits + device argmax/broadcast",
        )
    }
}

fn resolve_comm(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    ctx: &AccelContext,
) -> AccelDecision<CommAccelPolicy> {
    if config.tp_size == 1 {
        let reason = if config.pp_size > 1 {
            format!(
                "tp_size=1 intra-stage noop (PP={} inter-stage IB NCCL)",
                config.pp_size
            )
        } else {
            "tp_size=1 single-GPU noop".to_string()
        };
        return AccelDecision::fallback(CommAccelPolicy::SingleGpu, reason);
    }
    match ctx.effective_comm {
        CommBackendMode::PcieP2p if ctx.is_sm70 => {
            return AccelDecision::active(
                CommAccelPolicy::PcieSwitchP2p,
                format!(
                    "SM70 PCIe Switch P2P TP{} Pairwise Butterfly (>256 KiB) + 1-RTT LL",
                    config.tp_size
                ),
            );
        }
        CommBackendMode::HostMapped if ctx.is_sm70 => {
            return AccelDecision::active(
                CommAccelPolicy::PcieHostMappedLl,
                format!(
                    "SM70 PCIe host-mapped zero-copy TP{} LL collectives (no NVLink; CUDA Graphs supported)",
                    config.tp_size
                ),
            );
        }
        CommBackendMode::Nccl | CommBackendMode::PcieP2p | CommBackendMode::HostMapped => {
            return AccelDecision::fallback(
                CommAccelPolicy::NcclRing,
                format!(
                    "NCCL Ring collectives across TP{} (mode={})",
                    config.tp_size, ctx.effective_comm
                ),
            );
        }
        CommBackendMode::Auto | CommBackendMode::NvlinkP2p => {}
    }
    if ctx.is_tp2_or_4_nvlink
        && model_cfg.family == ModelFamily::Qwen35Dense
        && !ctx.is_llama_qwen
        && model_cfg.quant_scheme == QuantScheme::Nvfp4
        && config.repack_qpn2_on_load
    {
        return AccelDecision::active(
            CommAccelPolicy::DirectPushArRmsNorm,
            format!(
                "SM70 NVLink TP{} 1-stage DirectPush GEMM->mailbox + fused AR+RMSNorm",
                config.tp_size
            ),
        );
    }
    if ctx.is_tp4_nvlink
        && matches!(
            model_cfg.family,
            ModelFamily::Qwen4Moe | ModelFamily::DeepseekV41
        )
    {
        let pp_note = if config.pp_size > 1 {
            format!(" + PP{} IB NCCL stage boundary", config.pp_size)
        } else {
            String::new()
        };
        return AccelDecision::active(
            CommAccelPolicy::P2pLl1Rtt,
            format!("SM70 NVLink TP4 1-RTT zero-barrier P2P-LL collectives{pp_note}"),
        );
    }
    if ctx.is_sm70 {
        AccelDecision::active(
            CommAccelPolicy::P2pLl1Rtt,
            format!(
                "SM70 NVLink full-mesh TP{} P2P fused AR+RMSNorm",
                config.tp_size
            ),
        )
    } else {
        AccelDecision::fallback(
            CommAccelPolicy::NcclRing,
            "non-SM70 GPU; falling back to NCCL Ring AllReduce",
        )
    }
}

#[cfg(test)]
#[path = "accel_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "accel_spec_tests.rs"]
mod spec_tests;
