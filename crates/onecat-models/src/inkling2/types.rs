// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 & Inkling-2-Mini weight, loop controller, and metadata types.

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DevicePtr, OnecatDtype, OnecatGgmlType, OnecatQuantLayout, OnecatStream,
};
use onecat_plan::ModelConfig;
use onecat_weights::WeightArena;

use crate::LinearWeight;
use crate::blocks::{DenseMlpWeights, DenseQkvProj};

/// Packed `inkling2.config_meta` FP32 header version & slot counts.
pub const INKLING2_META_MAGIC: f32 = 202602.0;
pub const INKLING2_META_LEN: usize = 17;
pub const INKLING2_META_EXT_LEN: usize = 27;

/// Parsed Inkling-2-Mini architectural hyperparameters (populated from `inkling2.config_meta`
/// when present in `.1cw`, or safe defaults for legacy dense Inkling-2 packs).
#[derive(Debug, Clone)]
pub(super) struct Inkling2Meta {
    pub(super) d_rel: i32,
    pub(super) rel_extent: i32,
    pub(super) sliding_window: i32,
    pub(super) n_layers_per_attn_res_block: usize,
    pub(super) attn_res_normalize_values: bool,
    pub(super) use_value_norm_no_gamma: bool,
    pub(super) log_scaling_n_floor: i32,
    pub(super) log_scaling_alpha: f32,
    pub(super) qk_l2_clip_threshold: f32,
    pub(super) rel_l2_clip_threshold: f32,
    pub(super) final_logit_softcapping: f32,
    pub(super) num_experts: i32,
    pub(super) top_k: i32,
    pub(super) route_scale: f32,
    pub(super) swiglu_gate_cap: f32,
    pub(super) swiglu_up_cap: f32,
    pub(super) unpadded_vocab_size: i32,
    pub(super) has_local_layer_ids: bool,
    pub(super) local_layer_mask: u64,
    pub(super) loop_core_start: usize,
    pub(super) loop_core_end: usize,
    pub(super) loop_num_passes: usize,
    pub(super) loop_gate_rank: i32,
}

impl Inkling2Meta {
    fn from_model_cfg(model_cfg: &ModelConfig) -> Self {
        let unpadded = if model_cfg.unpadded_vocab_size > 0 {
            model_cfg.unpadded_vocab_size
        } else {
            model_cfg.vocab_size
        };
        Self {
            d_rel: 16,
            rel_extent: 1024,
            sliding_window: 1024,
            n_layers_per_attn_res_block: 6,
            attn_res_normalize_values: true,
            use_value_norm_no_gamma: true,
            log_scaling_n_floor: 0,
            log_scaling_alpha: 0.1,
            qk_l2_clip_threshold: 22.627_417,
            rel_l2_clip_threshold: 8.0,
            final_logit_softcapping: 0.0,
            num_experts: model_cfg.num_experts as i32,
            top_k: if model_cfg.num_experts_per_tok > 0 {
                model_cfg.num_experts_per_tok as i32
            } else {
                8
            },
            route_scale: 8.0,
            swiglu_gate_cap: 0.0,
            swiglu_up_cap: 0.0,
            unpadded_vocab_size: unpadded as i32,
            has_local_layer_ids: false,
            local_layer_mask: 0,
            loop_core_start: 0,
            loop_core_end: 0,
            loop_num_passes: 1,
            loop_gate_rank: 0,
        }
    }

    #[inline]
    pub(super) fn has_loop(&self) -> bool {
        self.loop_core_end > self.loop_core_start
            && self.loop_num_passes > 1
            && self.loop_gate_rank > 0
    }

    #[inline]
    pub(super) fn num_layer_visits(&self, num_layers: usize) -> usize {
        if self.has_loop() {
            let core_len = self
                .loop_core_end
                .min(num_layers)
                .saturating_sub(self.loop_core_start);
            num_layers + core_len * self.loop_num_passes.saturating_sub(1)
        } else {
            num_layers
        }
    }

    pub(super) fn resolve(
        arena: &WeightArena,
        model_cfg: &ModelConfig,
        stream: OnecatStream,
    ) -> Result<Self> {
        let mut meta = Self::from_model_cfg(model_cfg);
        let Some((tmeta, ptr)) = arena.get_opt("inkling2.config_meta") else {
            return Ok(meta);
        };
        let count: usize = tmeta.shape.iter().copied().product::<i64>().max(0) as usize;
        if count < INKLING2_META_LEN {
            return Ok(meta);
        }
        let vals = ops_mem::read_device_vec::<f32>(DevicePtr::from_raw(ptr), count, stream)?;
        if (vals[0] - INKLING2_META_MAGIC).abs() > 0.5 {
            return Ok(meta);
        }
        if vals[1] > 0.0 {
            meta.d_rel = vals[1].round() as i32;
        }
        if vals[2] > 0.0 {
            meta.rel_extent = vals[2].round() as i32;
        }
        if vals[3] >= 0.0 {
            meta.sliding_window = vals[3].round() as i32;
        }
        if vals[4] >= 1.0 {
            meta.n_layers_per_attn_res_block = vals[4].round() as usize;
        }
        meta.attn_res_normalize_values = vals[5] > 0.5;
        meta.use_value_norm_no_gamma = vals[6] > 0.5;
        meta.log_scaling_n_floor = vals[7].round().max(0.0) as i32;
        meta.log_scaling_alpha = vals[8];
        meta.qk_l2_clip_threshold = vals[9];
        meta.rel_l2_clip_threshold = vals[10];
        meta.final_logit_softcapping = vals[11];
        if vals[12] >= 0.0 {
            meta.num_experts = vals[12].round() as i32;
        }
        if vals[13] > 0.0 {
            meta.top_k = vals[13].round() as i32;
        }
        if vals[14] > 0.0 {
            meta.route_scale = vals[14];
        }
        meta.swiglu_gate_cap = vals[15];
        if count > 16 {
            meta.swiglu_up_cap = vals[16];
        }
        if count >= INKLING2_META_EXT_LEN {
            let unpadded = vals[17].round() as i32;
            if unpadded > 0 {
                meta.unpadded_vocab_size = unpadded;
            }
            meta.has_local_layer_ids = vals[18] > 0.5;
            let m0 = (vals[19].round().max(0.0) as u64) & 0xFFFF;
            let m1 = (vals[20].round().max(0.0) as u64) & 0xFFFF;
            let m2 = (vals[21].round().max(0.0) as u64) & 0xFFFF;
            let m3 = (vals[22].round().max(0.0) as u64) & 0xFFFF;
            meta.local_layer_mask = m0 | (m1 << 16) | (m2 << 32) | (m3 << 48);
            meta.loop_core_start = vals[23].round().max(0.0) as usize;
            meta.loop_core_end = vals[24].round().max(0.0) as usize;
            meta.loop_num_passes = (vals[25].round().max(1.0) as usize).max(1);
            meta.loop_gate_rank = vals[26].round().max(0.0) as i32;
        }
        Ok(meta)
    }
}

/// Static vs dynamic per-head causal Short-Conv1D parameterization.
pub(super) enum SConvOpKind {
    Static {
        weight: DevicePtr,
        bias: DevicePtr,
    },
    Dynamic {
        static_w: DevicePtr,
        weight_proj: LinearWeight,
        num_heads: i32,
        head_dim: i32,
    },
}

/// Persistent short causal Conv1D op descriptor bound to per-pass state pool indices.
pub(super) struct SConvOpWeights {
    pub(super) kind: SConvOpKind,
    pub(super) channels: i32,
    pub(super) kernel_size: i32,
    pub(super) apply_silu: bool,
    pub(super) is_residual_scaled: bool,
    pub(super) state_indices: Vec<usize>,
}

impl SConvOpWeights {
    #[inline]
    pub(super) fn state_idx(&self, pass_idx: usize) -> usize {
        self.state_indices
            .get(pass_idx)
            .copied()
            .or_else(|| self.state_indices.first().copied())
            .unwrap_or(0)
    }
}

pub(super) struct SConvMixerWeights {
    pub(super) in_proj: Option<LinearWeight>,
    pub(super) has_gate: bool,
    pub(super) sconv: SConvOpWeights,
    pub(super) out_proj: Option<LinearWeight>,
    pub(super) out_bias: DevicePtr,
}

pub(super) struct GqaMixerWeights {
    pub(super) qkv: DenseQkvProj,
    pub(super) q_norm_w: DevicePtr,
    pub(super) k_norm_w: DevicePtr,
    pub(super) o_proj: LinearWeight,
    pub(super) o_bias: DevicePtr,
    pub(super) kv_layer_idx: usize,
    pub(super) attn_sconv: Option<SConvOpWeights>,
}

/// Full `Inkling-2-Mini` Relative-Bias Attention weights (`d_rel=16, rel_extent=1024`,
/// separate Q/K/V input norms on global layers, L2-clipped Q/K/R, param-free V-norm,
/// per-token sinks, output gate, and K/V + post-attn causal short-convs).
pub(super) struct RelAttnWeights {
    pub(super) q_norm_in: DevicePtr,
    pub(super) k_norm_in: DevicePtr,
    pub(super) v_norm_in: DevicePtr,
    pub(super) has_separate_qkv_norms: bool,
    /// Contiguous `[3, H]` FP16 `[q_norm; k_norm; v_norm]` for global layers (empty on local).
    pub(super) attn_norm_stacked: DeviceBuffer,
    pub(super) wq_du: LinearWeight,
    pub(super) wr_du: Option<LinearWeight>,
    pub(super) gate_attn: Option<LinearWeight>,
    pub(super) attn_sink_proj: Option<LinearWeight>,
    pub(super) wk_dv: LinearWeight,
    pub(super) wv_dv: LinearWeight,
    pub(super) wo_ud: LinearWeight,
    pub(super) wo_bias: DevicePtr,
    pub(super) q_scale: DevicePtr,
    pub(super) r_scale: DevicePtr,
    pub(super) q_scale_per_head_only: bool,
    pub(super) r_scale_per_head_only: bool,
    pub(super) rel_logits_proj: DevicePtr,
    pub(super) k_sconv: Option<SConvOpWeights>,
    pub(super) v_sconv: Option<SConvOpWeights>,
    pub(super) attn_sconv: Option<SConvOpWeights>,
    pub(super) d_rel: i32,
    pub(super) rel_extent: i32,
    pub(super) sliding_window: i32,
    pub(super) is_local: bool,
    pub(super) kv_layer_indices: Vec<usize>,
}

impl RelAttnWeights {
    #[inline]
    pub(super) fn kv_layer_idx(&self, pass_idx: usize) -> usize {
        self.kv_layer_indices
            .get(pass_idx)
            .copied()
            .or_else(|| self.kv_layer_indices.first().copied())
            .unwrap_or(0)
    }

    /// Returns `(norm_weight_ptr, num_norm_streams)` suitable for `attn_res_stack_mix` and
    /// `loop_controller_blend_norm`.
    #[inline]
    pub(super) fn stacked_norm_ptr(&self) -> (DevicePtr, i32) {
        if self.has_separate_qkv_norms && !self.attn_norm_stacked.is_empty() {
            (DevicePtr::from_buf(&self.attn_norm_stacked), 3)
        } else {
            (self.q_norm_in, 1)
        }
    }
}

pub(super) enum LayerMixer {
    SConv(SConvMixerWeights),
    Gqa(GqaMixerWeights),
    RelAttn(Box<RelAttnWeights>),
}

/// Legacy 2-way cross-layer Attention-Residual blend (`alpha * cur + (1 - alpha) * prev`).
pub(super) enum AttnResBlend {
    StaticVec(DevicePtr),
    GateProj(LinearWeight),
}

/// Full `Inkling-2-Mini` block learned-query Attention-Residual stack weights (FP32, pre-scaled by `H^-0.5`).
pub(super) struct AttnResStackWeights {
    pub(super) attn_queries: Vec<DevicePtr>,
    pub(super) attn_query_counts: Vec<i32>,
    pub(super) mlp_queries: Vec<DevicePtr>,
    pub(super) output_query: DevicePtr,
    /// Owns converted FP32 query buffers only when loading legacy FP16 `.1cw` packs.
    pub(super) _owned_f32_queries: Vec<DeviceBuffer>,
    pub(super) block_size: usize,
    pub(super) normalize_values: bool,
}

/// Stacked 4-stream `(attn, k, v, mlp)` low-rank loop message controller weights for one core layer.
pub(super) struct LoopControllerWeights {
    /// FP16 `[4, gate_rank, 2 * hidden_size]`.
    pub(super) down_weight: DevicePtr,
    /// FP16 `[4, 2 * hidden_size, gate_rank]` (`[gain; forget]` per stream).
    pub(super) gain_forget_weight: DevicePtr,
}

/// Loop Transformer configuration (`loop_config`) + cross-pass message queries and controllers.
pub(super) struct LoopConfig {
    pub(super) core_start: usize,
    pub(super) core_end: usize,
    pub(super) num_passes: usize,
    pub(super) gate_rank: i32,
    /// FP32 `[core_len, 4, hidden_size]` pre-scaled by `H^-0.5`.
    pub(super) message_queries: DevicePtr,
    pub(super) controllers: Vec<LoopControllerWeights>,
}

/// Polymorphic MoE expert payload format for Inkling-2-Mini.
pub(super) enum Inkling2MoeFormat {
    Nvfp4 {
        w13_codes: DevicePtr,
        w13_scales: DevicePtr,
        w13_gscales: DevicePtr,
        w13_global_scale: f32,
        w2_codes: DevicePtr,
        w2_scales: DevicePtr,
        w2_gscales: DevicePtr,
        w2_global_scale: f32,
        layout: OnecatQuantLayout,
    },
    Dense {
        w13_weight: DevicePtr,
        w2_weight: DevicePtr,
        weight_dtype: OnecatDtype,
    },
    Fp8Block {
        w13_codes: DevicePtr,
        w13_scales: DevicePtr,
        w2_codes: DevicePtr,
        w2_scales: DevicePtr,
        block_n: i32,
        block_k: i32,
    },
    Wna16 {
        w13_qweight: DevicePtr,
        w13_scales: DevicePtr,
        w13_qzeros: DevicePtr,
        w2_qweight: DevicePtr,
        w2_scales: DevicePtr,
        w2_qzeros: DevicePtr,
        bits: i32,
        group_size: i32,
        zeros_are_fp16: bool,
        layout: OnecatQuantLayout,
    },
    GgufNative {
        w13_weight: DevicePtr,
        w2_weight: DevicePtr,
        w13_type: OnecatGgmlType,
        w2_type: OnecatGgmlType,
    },
}

pub(super) struct Inkling2MoeWeights {
    pub(super) gate: DevicePtr,
    pub(super) gate_bias: DevicePtr,
    pub(super) num_experts: i32,
    pub(super) top_k: i32,
    pub(super) inter_local: i32,
    pub(super) route_scale: f32,
    pub(super) swiglu_limit: f32,
    pub(super) swiglu_gate_cap: f32,
    pub(super) swiglu_up_cap: f32,
    pub(super) format: Inkling2MoeFormat,
}

pub(super) enum Inkling2Mlp {
    Dense(DenseMlpWeights),
    Moe(Box<Inkling2MoeWeights>),
}

impl Inkling2Mlp {
    #[inline]
    pub(super) fn inter_local(&self) -> i32 {
        match self {
            Self::Dense(d) => d.inter_local(),
            Self::Moe(m) => m.inter_local,
        }
    }
}

pub(super) struct Inkling2LayerWeights {
    pub(super) input_layernorm: DevicePtr,
    pub(super) post_attention_layernorm: DevicePtr,
    pub(super) attn_res: Option<AttnResBlend>,
    pub(super) mixer: LayerMixer,
    pub(super) mlp: Inkling2Mlp,
    pub(super) mlp_sconv: Option<SConvOpWeights>,
}

pub(super) struct SConvStateStorage {
    pub(super) conv_state: DeviceBuffer,
    pub(super) slot_bytes: usize,
}

pub(super) struct ResolvedWeights {
    pub(super) meta: Inkling2Meta,
    pub(super) embed_tokens: DevicePtr,
    pub(super) embed_norm: DevicePtr,
    pub(super) lm_head: LinearWeight,
    pub(super) lm_head_vocab_local: i32,
    pub(super) lm_head_vocab_offset: i32,
    pub(super) lm_head_sharded: bool,
    pub(super) final_norm: DevicePtr,
    pub(super) final_attn_res: Option<AttnResBlend>,
    pub(super) attn_res_stack: Option<AttnResStackWeights>,
    pub(super) loop_cfg: Option<LoopConfig>,
    pub(super) layers: Vec<Inkling2LayerWeights>,
    pub(super) num_kv_layers: usize,
    pub(super) num_swa_kv_layers: usize,
    pub(super) max_swa_window: usize,
    pub(super) num_layer_visits: usize,
    pub(super) sconv_specs: Vec<(i32, i32)>,
    pub(super) inter_local: i32,
    pub(super) max_sconv_channels: usize,
    pub(super) max_moe_experts: i32,
    pub(super) max_moe_top_k: i32,
    pub(super) has_output_gate: bool,
    pub(super) has_sconv_gate: bool,
    pub(super) has_dynamic_sconv: bool,
    pub(super) has_rel_attn: bool,
    pub(super) has_separate_qkv_norms: bool,
    pub(super) has_rel_r: bool,
    pub(super) has_rel_sink: bool,
    pub(super) has_attn_res: bool,
    pub(super) has_attn_res_proj: bool,
    pub(super) attn_res_block_size: usize,
    pub(super) needs_fused_proj: bool,
    pub(super) needs_mlp_aux: bool,
    pub(super) needs_dense_mlp_bufs: bool,
}
