// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Shared Zero-Unsafe Runtime Building Blocks & `ModelContext` Helpers.

pub mod cancel_gate;
pub mod dcp;
pub mod dense_ops;
pub mod dflash2;
pub mod embed_pool;
pub mod gdn_pool;
pub mod graph_runner;
pub mod kv_arena;
pub mod lm_head;
mod lm_head_fast;
pub mod lm_head_quant;
pub mod lora;
pub mod moe_dispatch;
pub mod spec_driver;
pub mod spec_selector;
pub mod spec_timing;
pub mod step_io;
mod step_io_ring;
pub mod vision_bridge;

pub use cancel_gate::{
    CANCEL_PACER_MIN_TOKENS, ForwardOutcome, LayerCancelPacer, StepCancelContext, StepCancelGate,
};
pub use dcp::{DcpAttentionArgs, DcpAttentionState, VocabParallelEmbed};
pub use dense_ops::{DenseGqaBuffers, DenseGqaDims, forward_dense_gqa_attn, forward_dense_mlp};
pub use dflash2::{
    DFLASH2_LEGACY_META_LEN, DFLASH2_MAX_TARGETS, DFLASH2_META_LEN, DFlash2CtxScratch,
    DFlash2CtxScratchRef, DFlash2DraftHeadMode, DFlash2HostConfig, DFlash2Meta, DFlash2RoundLayout,
    DFlash2Shared, PackedM8Weight, SharedDFlash2Engine, detect_dflash2_meta, df_kv_buffer_layout,
    df_kv_bytes_per_block, has_dflash2_weights, parse_dflash2_meta_slice,
};
pub use embed_pool::{
    PoolingStrategy, build_dummy_embed_step, decode_f32_base64, encode_f32_base64, f16_to_f32,
    l2_normalize_in_place, pool_and_normalize, pool_hidden, read_fp16_hidden_f32,
};

pub use gdn_pool::{
    GDN_VERIFY_TMAX, GdnLayerStorage, GdnPoolConfig, GdnReplayState, GdnSlotMapper, HybridGdnPool,
    compute_prefix_gdn_slots, verify_replay_dims_eligible,
};
pub use graph_runner::{BucketedGraphRunner, DEFAULT_PRIORITY_BUCKETS, GraphBucketPolicy};
pub use kv_arena::{KvBlockSliceDesc, KvLayerStorage, PagedKvArena};
pub use lm_head::{LmHeadConfig, LmHeadWeight, UnifiedLmHead, finish_ngram_verify_lm_head};
pub use lm_head_quant::{BoundedW8A8State, HotNvfp4DraftHead, HotQpnDraftHead, PackedQpnWeight};
pub use moe_dispatch::{MoeExpertDims, MoeExperts, MoeForwardArgs, forward_moe_experts};
pub use spec_driver::{NgramLookupDrafter, SpecRoundHelpers, SpecRoundOutcome, SpeculativeDriver};
pub use spec_selector::{DEFAULT_SELECTOR_TOP_K, SpecCandidateSelector};
pub use spec_timing::{SpecGpuTimer, SpecGpuTiming};
pub use step_io::{StepDeviceStaging, StepStagingConfig};
pub use vision_bridge::{VisionBridge, VisionEmbedCacheHook};

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatCommRmsNormDesc, OnecatError,
    OnecatRmsNormDesc, OnecatStatus, OnecatStream, Session,
};
use onecat_plan::{AccelerationProfile, SM70ExecutionPlan};
use onecat_weights::WeightArena;

use crate::LinearWeight;

/// Shared immutable rank/plan context carried by model runners.
#[derive(Debug, Clone)]
pub struct ModelContext {
    pub rank: usize,
    pub tp_size: usize,
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub rms_eps: f32,
    pub gemma_rms_norm: bool,
    pub accel: AccelerationProfile,
}

impl ModelContext {
    pub fn from_plan(
        rank: usize,
        vocab_size: i32,
        hidden_size: i32,
        rms_eps: f32,
        gemma_rms_norm: bool,
        plan: &SM70ExecutionPlan,
    ) -> Self {
        Self {
            rank,
            tp_size: plan.tp_size,
            vocab_size,
            hidden_size,
            rms_eps,
            gemma_rms_norm,
            accel: plan.accel.clone(),
        }
    }
}

/// Extracts `Comm` for TP > 1 operations without ever panicking.
#[inline]
pub fn require_comm<'a>(comm: Option<&'a Comm>, context: &str) -> Result<&'a Comm> {
    comm.ok_or_else(|| anyhow::anyhow!("TP > 1 requires Comm ({context})"))
}

/// Returns `true` iff `err` originated from `OnecatStatus::ONECAT_ERR_UNSUPPORTED`.
#[inline]
pub fn is_unsupported(err: &anyhow::Error) -> bool {
    matches!(
        err.downcast_ref::<OnecatError>(),
        Some(OnecatError::Abi {
            status: OnecatStatus::ONECAT_ERR_UNSUPPORTED,
            ..
        })
    )
}

/// Computes `max_batch` consistently from `SM70ExecutionPlan` graph buckets and concurrency.
#[inline]
pub fn resolve_max_batch(plan: &SM70ExecutionPlan) -> usize {
    plan.graph_buckets
        .iter()
        .copied()
        .max()
        .unwrap_or(plan.max_concurrency)
        .max(plan.max_concurrency)
        .max(1)
}

/// Shared linear projection dispatch with optional bias.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn forward_linear_opt_bias(
    sess: &Session,
    w: &LinearWeight,
    bias: DevicePtr,
    input: DevicePtr,
    output: DeviceMutPtr,
    m: i32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    w.forward_bias(
        sess,
        input.as_ptr(),
        bias.as_ptr(),
        output.as_mut_ptr(),
        m,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )
}

/// Shared TP AllReduce + Residual Add + RMSNorm helper (with TP2/4 prefill PUSH-RS-AG fast path).
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn all_reduce_add_rms_norm_dense(
    comm: Option<&Comm>,
    tp_size: usize,
    needs_tp_ar: bool,
    d_hidden: &DeviceBuffer,
    d_residual: &DeviceBuffer,
    norm_weight: DevicePtr,
    num_tokens: i32,
    hidden_size: i32,
    rms_eps: f32,
    gemma_rms_norm: bool,
    stream: OnecatStream,
) -> Result<()> {
    let h_ptr = DeviceMutPtr::from_buf(d_hidden);
    let r_ptr = DeviceMutPtr::from_buf(d_residual);
    if needs_tp_ar && tp_size > 1 {
        let comm_ref = require_comm(comm, "all_reduce_add_rms_norm_dense")?;
        let comm_desc = OnecatCommRmsNormDesc {
            hidden_inout: h_ptr.as_mut_ptr(),
            residual_inout: r_ptr.as_mut_ptr(),
            norm_weight: norm_weight.as_ptr(),
            num_tokens,
            hidden_size,
            eps: rms_eps,
            gemma_style: gemma_rms_norm,
            ..Default::default()
        };
        if num_tokens >= 128
            && (tp_size == 2 || tp_size == 4)
            && (num_tokens as usize).is_multiple_of(tp_size)
            && ops_comm::prefill_push_rs_rms_norm_ag_fp16(comm_ref, &comm_desc, stream).is_ok()
        {
            return Ok(());
        }
        ops_comm::all_reduce_rms_norm_fp16(comm_ref, &comm_desc, stream)
    } else {
        ops_norm::fused_add_rms_norm_fp16(
            &OnecatRmsNormDesc {
                hidden_inout: h_ptr.as_mut_ptr(),
                residual_inout: r_ptr.as_mut_ptr(),
                weight: norm_weight.as_ptr(),
                num_tokens,
                hidden_size,
                eps: rms_eps,
                gemma_style: gemma_rms_norm,
                ..Default::default()
            },
            stream,
        )
    }
}

// ============================================================================
// Shared Dense GQA / SwiGLU Weight Binding Helpers (used by `llama_qwen` & `inkling2`)
// ============================================================================

pub enum DenseKvProj {
    Fused {
        kv_proj: LinearWeight,
        bias: DevicePtr,
    },
    Separate {
        k_proj: LinearWeight,
        k_bias: DevicePtr,
        v_proj: LinearWeight,
        v_bias: DevicePtr,
    },
}

pub enum DenseQkvProj {
    FusedAll {
        qkv_proj: LinearWeight,
        bias: DevicePtr,
        has_gate: bool,
    },
    Separate {
        q_proj: LinearWeight,
        q_bias: DevicePtr,
        q_gate_proj: Option<LinearWeight>,
        kv: DenseKvProj,
    },
}

impl DenseQkvProj {
    #[inline]
    pub fn has_output_gate(&self) -> bool {
        match self {
            Self::FusedAll { has_gate, .. } => *has_gate,
            Self::Separate { q_gate_proj, .. } => q_gate_proj.is_some(),
        }
    }

    #[inline]
    pub fn uses_fused_buffer(&self) -> bool {
        match self {
            Self::FusedAll { .. } => true,
            Self::Separate { kv, .. } => matches!(kv, DenseKvProj::Fused { .. }),
        }
    }
}

pub enum DenseMlpWeights {
    FusedGateUp {
        gate_up_proj: LinearWeight,
        down_proj: LinearWeight,
        down_bias: DevicePtr,
    },
    Separate {
        gate_proj: LinearWeight,
        up_proj: LinearWeight,
        down_proj: LinearWeight,
        down_bias: DevicePtr,
    },
}

impl DenseMlpWeights {
    #[inline]
    pub fn is_separate(&self) -> bool {
        matches!(self, Self::Separate { .. })
    }

    #[inline]
    pub fn inter_local(&self) -> i32 {
        match self {
            Self::FusedGateUp { gate_up_proj, .. } => gate_up_proj.out_features() / 2,
            Self::Separate { gate_proj, .. } => gate_proj.out_features(),
        }
    }
}

pub fn get_tensor_any<S: AsRef<str>>(arena: &WeightArena, names: &[S]) -> Result<DevicePtr> {
    for name in names {
        if let Some((_, ptr)) = arena.get_opt(name.as_ref()) {
            return Ok(DevicePtr::from_raw(ptr));
        }
    }
    let tried: Vec<&str> = names.iter().map(AsRef::as_ref).collect();
    bail!(
        "missing required tensor in WeightArena (tried: {})",
        tried.join(", ")
    )
}

pub fn get_tensor_opt_any<S: AsRef<str>>(arena: &WeightArena, names: &[S]) -> DevicePtr {
    for name in names {
        if let Some((_, ptr)) = arena.get_opt(name.as_ref()) {
            return DevicePtr::from_raw(ptr);
        }
    }
    DevicePtr::null()
}

pub fn resolve_linear_opt(
    arena: &WeightArena,
    prefixes: &[String],
    suffix: &str,
) -> Option<(LinearWeight, DevicePtr)> {
    for p in prefixes {
        let full = format!("{p}.{suffix}");
        if let Some(w) = LinearWeight::resolve_opt(arena, &full) {
            let bias = arena
                .get_opt(&format!("{full}.bias"))
                .map_or(DevicePtr::null(), |(_, ptr)| DevicePtr::from_raw(ptr));
            return Some((w, bias));
        }
    }
    None
}

pub fn resolve_linear(
    arena: &WeightArena,
    prefixes: &[String],
    suffix: &str,
) -> Result<(LinearWeight, DevicePtr)> {
    resolve_linear_opt(arena, prefixes, suffix).ok_or_else(|| {
        let tried: Vec<String> = prefixes.iter().map(|p| format!("{p}.{suffix}")).collect();
        anyhow::anyhow!(
            "missing required linear projection (tried: {})",
            tried.join(", ")
        )
    })
}

pub fn resolve_dense_qkv_proj(
    arena: &WeightArena,
    prefixes: &[String],
    q_dim_local: i32,
    kv_dim_local: i32,
    attn_output_gate: bool,
) -> Result<DenseQkvProj> {
    if let Some((qkv_proj, bias)) = resolve_linear_opt(arena, prefixes, "qkv_gate_proj")
        .or_else(|| resolve_linear_opt(arena, prefixes, "qkv_proj"))
    {
        let n = qkv_proj.out_features();
        let has_gate = if n == 2 * q_dim_local + 2 * kv_dim_local {
            true
        } else if n == q_dim_local + 2 * kv_dim_local {
            false
        } else {
            bail!(
                "fused QKV out_features={n} does not match q_dim={q_dim_local}, kv_dim={kv_dim_local}"
            );
        };
        return Ok(DenseQkvProj::FusedAll {
            qkv_proj,
            bias,
            has_gate,
        });
    }
    let (q_proj, q_bias) = resolve_linear(arena, prefixes, "q_proj")?;
    let q_gate_proj = if attn_output_gate {
        resolve_linear_opt(arena, prefixes, "q_gate_proj").map(|(w, _)| w)
    } else {
        None
    };
    let kv = if let Some((kv_proj, bias)) = resolve_linear_opt(arena, prefixes, "kv_proj") {
        DenseKvProj::Fused { kv_proj, bias }
    } else {
        let (k_proj, k_bias) = resolve_linear(arena, prefixes, "k_proj")?;
        let (v_proj, v_bias) = resolve_linear(arena, prefixes, "v_proj")?;
        DenseKvProj::Separate {
            k_proj,
            k_bias,
            v_proj,
            v_bias,
        }
    };
    Ok(DenseQkvProj::Separate {
        q_proj,
        q_bias,
        q_gate_proj,
        kv,
    })
}

pub fn resolve_dense_mlp(arena: &WeightArena, prefixes: &[String]) -> Result<DenseMlpWeights> {
    let (down_proj, down_bias) = resolve_linear(arena, prefixes, "down_proj")?;
    if let Some((gate_up_proj, _)) = resolve_linear_opt(arena, prefixes, "gate_up_proj") {
        return Ok(DenseMlpWeights::FusedGateUp {
            gate_up_proj,
            down_proj,
            down_bias,
        });
    }
    let (gate_proj, _) = resolve_linear(arena, prefixes, "gate_proj")?;
    let (up_proj, _) = resolve_linear(arena, prefixes, "up_proj")?;
    Ok(DenseMlpWeights::Separate {
        gate_proj,
        up_proj,
        down_proj,
        down_bias,
    })
}

/// Resolves a standard LM head `LinearWeight` (vocab-sharded, full, or tied to `embed_tokens`).
#[allow(clippy::too_many_arguments)]
pub fn resolve_linear_lm_head(
    arena: &WeightArena,
    candidates: &[&str],
    embed_tokens: DevicePtr,
    tie_word_embeddings: bool,
    vocab_size: i32,
    hidden_size: i32,
    tp_size: usize,
    rank: usize,
) -> Result<(LinearWeight, i32, i32, bool)> {
    for &name in candidates {
        if let Some(w) = LinearWeight::resolve_opt(arena, name) {
            let n = w.out_features();
            if n == vocab_size {
                return Ok((w, vocab_size, 0, false));
            } else if n > 0 && n * (tp_size as i32) == vocab_size {
                return Ok((w, n, (rank as i32) * n, true));
            } else {
                bail!(
                    "unexpected lm_head '{name}' out_features={n} for vocab_size={vocab_size} tp={tp_size}"
                );
            }
        }
    }
    if tie_word_embeddings {
        let tied = LinearWeight::Fp16 {
            weight: embed_tokens,
            n: vocab_size,
            k: hidden_size,
        };
        Ok((tied, vocab_size, 0, false))
    } else {
        bail!("lm_head weight missing in WeightArena and tie_word_embeddings=false");
    }
}
