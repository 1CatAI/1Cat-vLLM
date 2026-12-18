// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Inkling-2 & Inkling-2-Mini Rank Runner
// (Loop Transformer + SConv + RelAttn + Block AttnRes + Softcap MoE + Vision + DSpark-7 + Prefix Cache).

mod attn_res;
mod dspark;
mod dspark_load;
mod dspark_markov;
mod forward;
mod hicache;
#[cfg(test)]
mod integration_tests;
mod loop_blend;
mod loop_blend_mode;
mod loop_ctrl;
mod moe;
mod rel_attn;
mod runner;
mod sconv;
mod swa_ring;
mod swa_ring_ops;
mod types;
mod weights;
mod weights_helpers;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Session};
use onecat_plan::{
    AccelDecision, AccelerationProfile, ModelConfig, SM70ExecutionPlan, SpecAccelPolicy,
};
use onecat_vision::resolve_mrope_config;
use onecat_weights::WeightArena;
use tracing::info;

use crate::blocks::{
    LmHeadConfig, LmHeadWeight, NgramLookupDrafter, PagedKvArena, StepDeviceStaging,
    StepStagingConfig, UnifiedLmHead, VisionBridge, resolve_max_batch,
};

use self::attn_res::AttnResStackState;
use self::dspark_load::Inkling2DSparkState;
use self::loop_blend_mode::{
    LoopBlendMode, effective_loop_blend_mode, loop_blend_buffer_plan, resolve_loop_blend_mode_auto,
};
use self::swa_ring::SwaRingManager;
use self::types::{AttnResBlend, Inkling2LayerWeights, LoopConfig, SConvStateStorage};
use self::weights::resolve_weights;

pub struct Inkling2Rank {
    // Keep WeightArena alive for the full lifetime of bound DevicePtr handles.
    _arena: WeightArena,
    pub(super) rank: usize,
    pub(super) tp_size: usize,
    pub(super) accel: AccelerationProfile,

    // Per-rank model dimensions & Inkling-2-Mini hyperparameters
    pub(super) vocab_size: i32,
    pub(super) unpadded_vocab_size: i32,
    pub(super) hidden_size: i32,
    pub(super) inter_local: i32,
    pub(super) local_q_heads: i32,
    pub(super) local_kv_heads: i32,
    pub(super) head_dim: i32,
    pub(super) rotary_dim: i32,
    pub(super) rope_theta: f32,
    pub(super) mrope_section: [i32; 3],
    pub(super) mrope_interleaved: bool,
    pub(super) rms_eps: f32,
    pub(super) gemma_rms_norm: bool,
    pub(super) has_attn_res: bool,
    pub(super) attn_res_block_size: usize,
    pub(super) num_layer_visits: usize,
    pub(super) use_value_norm_no_gamma: bool,
    pub(super) log_scaling_n_floor: i32,
    pub(super) log_scaling_alpha: f32,
    pub(super) qk_l2_clip_threshold: f32,
    pub(super) rel_l2_clip_threshold: f32,
    pub(super) final_logit_softcapping: f32,

    // Capacity, CUDA Graph padding sentinels & prefix state snapshot pool
    pub(super) graph_max_kv_len: i32,
    pub(super) usable_state_slots: usize,
    pub(super) dummy_state_slot: i32,
    pub(super) num_prefix_state_slots: usize,

    // Bound weights into `_arena`
    pub(super) embed_tokens: DevicePtr,
    pub(super) embed_norm: DevicePtr,
    pub(super) final_norm: DevicePtr,
    final_attn_res: Option<AttnResBlend>,
    loop_cfg: Option<LoopConfig>,
    layers: Vec<Inkling2LayerWeights>,

    // Shared runtime blocks + Vision + Block AttnRes + DSpark-7 + N-gram fallback
    pub(super) cos_sin_cache: DeviceBuffer,
    pub(super) kv_arena: PagedKvArena,
    swa_ring: Option<SwaRingManager>,
    pub(super) step_io: StepDeviceStaging,
    pub(super) lm_head: UnifiedLmHead,
    pub(super) vision: VisionBridge,
    attn_res_stack: Option<AttnResStackState>,
    dspark: Option<Inkling2DSparkState>,
    pub(super) ngram_drafter: Option<NgramLookupDrafter>,
    sconv_states: Vec<SConvStateStorage>,
    pub(super) d_unit_q_start: DeviceBuffer,
    pub(super) d_verify_out_slots: DeviceBuffer,

    // Fixed activation, Loop Controller, SConv, RelAttn, MoE, and AttnRes scratch buffers
    pub(super) d_hidden: DeviceBuffer,
    pub(super) d_residual: DeviceBuffer,
    pub(super) d_block_anchor: DeviceBuffer,
    pub(super) d_blend_tmp: DeviceBuffer,
    pub(super) d_alpha_raw: DeviceBuffer,
    pub(super) d_alpha: DeviceBuffer,
    pub(super) d_ones: DeviceBuffer,
    pub(super) d_zero_ids: DeviceBuffer,
    pub(super) d_tau_fp32: DeviceBuffer,
    pub(super) d_sconv_dyn: DeviceBuffer,
    pub(super) d_ctrl_pair: DeviceBuffer,
    pub(super) d_ctrl_mid: DeviceBuffer,
    pub(super) d_ctrl_gf: DeviceBuffer,
    loop_blend_mode: LoopBlendMode,
    pub(super) d_rel_k_in: DeviceBuffer,
    pub(super) d_rel_v_in: DeviceBuffer,
    pub(super) d_rel_r: DeviceBuffer,
    pub(super) d_rel_sink: DeviceBuffer,
    pub(super) d_sconv_in: DeviceBuffer,
    pub(super) d_sconv_out: DeviceBuffer,
    pub(super) d_sconv_gate: DeviceBuffer,
    pub(super) d_fused_proj: DeviceBuffer,
    pub(super) d_q: DeviceBuffer,
    pub(super) d_gate: DeviceBuffer,
    pub(super) d_k: DeviceBuffer,
    pub(super) d_v: DeviceBuffer,
    pub(super) d_attn_out: DeviceBuffer,
    pub(super) d_gate_up: DeviceBuffer,
    pub(super) d_mlp_mid: DeviceBuffer,
    pub(super) d_mlp_aux: DeviceBuffer,
    pub(super) d_router_logits: DeviceBuffer,
    pub(super) d_expert_ids: DeviceBuffer,
    pub(super) d_expert_weights: DeviceBuffer,
    pub(super) d_moe_out: DeviceBuffer,
    pub(super) d_workspace: DeviceBuffer,
}

impl Inkling2Rank {
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        let tp_size = plan.tp_size;
        let hidden_size = model_cfg.hidden_size as i32;
        let vocab_size = model_cfg.vocab_size as i32;
        let local_q_heads = (model_cfg.num_attention_heads / tp_size) as i32;
        let local_kv_heads = (model_cfg.num_key_value_heads / tp_size).max(1) as i32;
        let head_dim = model_cfg.head_dim as i32;
        let rotary_dim = model_cfg.rotary_dim as i32;
        let block_size = plan.block_size as i32;
        let stream = sess.compute_stream();

        let resolved = resolve_weights(sess, &arena, model_cfg, plan, rank, stream)?;
        let inter_local = resolved.inter_local;
        let num_layers = resolved.layers.len();
        let num_kv_layers = resolved.num_kv_layers;
        let num_swa_kv_layers = resolved.num_swa_kv_layers;
        let total_attn_kv_layers = num_kv_layers + num_swa_kv_layers;
        let num_layer_visits = resolved.num_layer_visits;
        let num_sconv_ops = resolved.sconv_specs.len();
        let has_loop = resolved.loop_cfg.is_some();
        let unpadded_vocab_size = resolved.meta.unpadded_vocab_size;

        if total_attn_kv_layers > 0 && (local_q_heads <= 0 || head_dim <= 0) {
            bail!("invalid Inkling2Rank head dims: q_heads={local_q_heads}, head_dim={head_dim}");
        }
        let needs_rope_cache = total_attn_kv_layers > 0 && !resolved.has_rel_attn;
        if needs_rope_cache && (rotary_dim <= 0 || rotary_dim % 2 != 0) {
            bail!("invalid Inkling2Rank rotary_dim={rotary_dim}");
        }

        let max_pos = plan.max_context.max(1024);
        let cos_sin_cache = if needs_rope_cache {
            let buf =
                sess.alloc_buffer(max_pos * (rotary_dim as usize) * std::mem::size_of::<f32>())?;
            ops_attention::rope_init_fp64_cache(
                DeviceMutPtr::from_buf(&buf),
                max_pos as i32,
                rotary_dim,
                model_cfg.rope_theta,
                model_cfg.yarn_factor,
                stream,
            )?;
            buf
        } else {
            sess.alloc_buffer(0)?
        };

        let max_batch = resolve_max_batch(plan);
        let max_blocks_per_seq_cap = plan.max_context.div_ceil(plan.block_size) + 1;
        let prelim_step_tokens = plan.prefill_chunk.max(max_batch).max(256);

        let dspark_kv_budget = if plan.mtp_steps > 0 {
            Inkling2DSparkState::peek_kv_budget(&arena, stream)?
        } else {
            None
        };
        let num_prefix_state_slots = if plan.enable_prefix_cache
            && (!resolved.sconv_specs.is_empty() || num_swa_kv_layers > 0)
        {
            16usize
        } else {
            0usize
        };
        let max_swa_window = resolved
            .max_swa_window
            .max(dspark_kv_budget.map_or(0, |b| b.swa_window));
        let dspark_global_layers = dspark_kv_budget.map_or(0, |b| b.num_global_layers);
        let dspark_swa_layers = dspark_kv_budget.map_or(0, |b| b.num_swa_layers);
        let cache_layout = onecat_plan::Inkling2CacheLayout::resolve(
            num_kv_layers,
            num_swa_kv_layers,
            dspark_global_layers,
            dspark_swa_layers,
            plan.kv_codec,
            block_size as usize,
            local_kv_heads as usize,
            head_dim as usize,
            max_swa_window,
            plan.prefill_chunk.max(plan.mtp_steps + 1),
            max_batch,
            num_prefix_state_slots,
        );
        let num_swa_active_rings = cache_layout.num_active_rings;
        let swa_ring_blocks = cache_layout.ring_blocks;
        let swa_tail_blocks = cache_layout.tail_blocks;
        let swa_ring_total_blocks = cache_layout.swa_ring_total_blocks;
        let swa_prefix_total_blocks = cache_layout.swa_prefix_total_blocks;
        let swa_fixed_bytes = cache_layout.total_swa_fixed_bytes;
        let total_kv_per_block = cache_layout.total_global_bytes_per_block.max(1);
        let weight_delta = (arena.manifest.arena_bytes as usize)
            .saturating_sub(plan.vram.estimated_weights_bytes as usize);
        let extra_scratch = (if dspark_kv_budget.is_some() {
            640 * 1024 * 1024
        } else {
            256 * 1024 * 1024
        }) + (if has_loop { 192 * 1024 * 1024 } else { 0 });
        let avail_kv_bytes = (plan.vram.kv_cache_bytes as usize).saturating_sub(
            weight_delta
                .saturating_add(extra_scratch)
                .saturating_add(swa_fixed_bytes),
        );
        let total_kv_blocks = if num_swa_kv_layers > 0 {
            avail_kv_bytes / total_kv_per_block
        } else {
            (avail_kv_bytes / total_kv_per_block).min(plan.vram.num_kv_blocks)
        };
        onecat_plan::VramBudget::require_blocks(total_kv_blocks, 16)?;

        let kv_arena = PagedKvArena::alloc(
            sess,
            num_kv_layers,
            total_kv_blocks,
            block_size as usize,
            local_kv_heads as usize,
            head_dim as usize,
            plan.kv_codec,
            stream,
        )?;

        let lm_head_fp16_ptr = match resolved.lm_head {
            crate::LinearWeight::Fp16 { weight, .. } => Some(weight),
            _ => None,
        };
        let dspark = if plan.mtp_steps > 0 {
            Inkling2DSparkState::try_load(
                sess,
                &arena,
                plan,
                hidden_size,
                num_layer_visits,
                model_cfg.rms_norm_eps,
                prelim_step_tokens,
                max_batch,
                max_blocks_per_seq_cap,
                total_kv_blocks,
                swa_ring_total_blocks,
                swa_prefix_total_blocks,
                rank,
                lm_head_fp16_ptr,
                resolved.lm_head_vocab_local,
                stream,
            )?
        } else {
            None
        };

        let mut accel = plan.accel.clone();
        let dspark_k = dspark.as_ref().map_or(0, Inkling2DSparkState::steps);
        let dspark_max_b = dspark.as_ref().map_or(0, Inkling2DSparkState::max_batch);
        let ngram_k = if dspark.is_none()
            && plan.mtp_steps > 0
            && plan.accel.spec.policy == SpecAccelPolicy::NgramLookup
            && plan.accel.spec.active
        {
            plan.accel.spec_draft_steps
        } else {
            0
        };
        let ngram_max_batch = if ngram_k > 0 { max_batch.min(8) } else { 0 };
        if dspark.is_some() {
            accel.spec = AccelDecision::active(
                SpecAccelPolicy::DSparkMarkov,
                format!("Inkling2 DSpark-{dspark_k} loaded from .1cw"),
            );
            accel.spec_draft_steps = dspark_k;
        }
        let active_spec_k = dspark_k.max(ngram_k);
        let active_spec_batch = dspark_max_b.max(ngram_max_batch);
        let max_verify_tokens = active_spec_batch * (active_spec_k + 1);

        let usable_state_slots = max_batch + 2 + max_verify_tokens;
        let dummy_state_slot = usable_state_slots as i32;
        let prefix_slot_start = (usable_state_slots + 1) as i32;
        let total_state_slots = usable_state_slots + 1 + num_prefix_state_slots;

        let mut sconv_states = Vec::with_capacity(num_sconv_ops);
        for &(channels, kernel_size) in &resolved.sconv_specs {
            let state_len = (kernel_size as usize).saturating_sub(1);
            let slot_bytes = (channels as usize) * state_len * 2;
            let conv_state = sess.alloc_zeroed(total_state_slots * slot_bytes, stream)?;
            sconv_states.push(SConvStateStorage {
                conv_state,
                slot_bytes,
            });
        }

        let (d_unit_q_start, d_verify_out_slots) = if active_spec_k > 0 && !sconv_states.is_empty()
        {
            let unit_q = sess.alloc_buffer(8)?;
            unit_q.copy_from_host_slice(&[0i32, 1i32], stream)?;
            let out_slots = sess.alloc_zeroed(max_verify_tokens.max(1) * 4, stream)?;
            (unit_q, out_slots)
        } else {
            (sess.alloc_buffer(0)?, sess.alloc_buffer(0)?)
        };

        let max_step_tokens = prelim_step_tokens.max(max_verify_tokens);
        let max_logit_rows = max_batch.max(max_verify_tokens);
        let graph_max_kv_len = plan.max_context.min(1_048_576) as i32;

        let swa_ring = if num_swa_kv_layers > 0 {
            Some(SwaRingManager::alloc(
                sess,
                num_swa_kv_layers,
                num_swa_active_rings,
                swa_ring_blocks,
                swa_tail_blocks,
                max_swa_window,
                block_size as usize,
                local_kv_heads as usize,
                head_dim as usize,
                plan.kv_codec,
                total_state_slots,
                dummy_state_slot,
                prefix_slot_start,
                num_prefix_state_slots,
                max_batch,
                max_step_tokens,
                max_blocks_per_seq_cap,
                stream,
            )?)
        } else {
            None
        };

        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens,
                max_batch,
                max_pad_tokens: max_batch.max(max_verify_tokens),
                max_blocks_per_seq_cap,
                dummy_kv_block: kv_arena.dummy_block,
                dummy_state_slot,
                has_slot_mapping: true,
                has_state_slots: true,
                has_token_to_seq: false,
                has_mrope_positions: false,
            },
            stream,
        )?;

        let lm_head = UnifiedLmHead::new(
            sess,
            LmHeadConfig {
                rank,
                tp_size,
                vocab_size,
                hidden_size,
                vocab_local: resolved.lm_head_vocab_local,
                vocab_offset: resolved.lm_head_vocab_offset,
                sharded: resolved.lm_head_sharded,
                max_logit_rows,
                max_full_logit_rows: max_logit_rows,
                max_last_hidden_rows: max_batch,
                alloc_packed_argmax: false,
                alloc_verify_tokens: max_verify_tokens.max(1),
                lm_head_policy: plan.accel.lm_head.policy,
                top1_policy: plan.accel.lm_head_top1.policy,
                weight: LmHeadWeight::Linear(resolved.lm_head),
            },
            stream,
        )?;

        let vision = VisionBridge::from_arena(sess, &arena, hidden_size, stream)?;
        let num_core_layers = resolved
            .loop_cfg
            .as_ref()
            .map_or(0, |lc| lc.core_end.saturating_sub(lc.core_start));
        let attn_res_stack = if let Some(stack_w) = resolved.attn_res_stack {
            Some(AttnResStackState::alloc(
                sess,
                stack_w,
                num_layers,
                max_step_tokens,
                hidden_size,
                has_loop,
                num_core_layers,
            )?)
        } else {
            None
        };
        let ngram_drafter = if ngram_k > 0 {
            Some(NgramLookupDrafter::new(
                ngram_k,
                ngram_max_batch,
                usable_state_slots,
            ))
        } else {
            None
        };

        let q_dim_local = (local_q_heads * head_dim) as usize;
        let kv_dim_local = (local_kv_heads * head_dim) as usize;
        let sconv_cols = resolved.max_sconv_channels;
        let fused_cols = if resolved.needs_fused_proj {
            let q_mult = if resolved.has_output_gate { 2 } else { 1 };
            (q_mult * q_dim_local + 2 * kv_dim_local).max(2 * sconv_cols)
        } else {
            0
        };
        let hidden_buf_bytes = max_step_tokens * (hidden_size as usize) * 2;

        let d_hidden = sess.alloc_buffer(hidden_buf_bytes)?;
        let d_residual = sess.alloc_buffer(hidden_buf_bytes)?;
        let d_block_anchor = sess.alloc_buffer(if resolved.has_attn_res {
            hidden_buf_bytes
        } else {
            0
        })?;
        let d_blend_tmp = sess.alloc_buffer(hidden_buf_bytes)?;
        let d_alpha_raw = sess.alloc_buffer(if resolved.has_attn_res_proj {
            hidden_buf_bytes
        } else {
            0
        })?;
        let d_alpha = sess.alloc_buffer(if resolved.has_attn_res {
            hidden_buf_bytes
        } else {
            0
        })?;
        let d_ones = if resolved.has_attn_res_proj {
            let buf = sess.alloc_buffer(hidden_buf_bytes)?;
            let ones_fp16 = vec![0x3C00u16; max_step_tokens * (hidden_size as usize)];
            buf.copy_from_host_slice(&ones_fp16, stream)?;
            ops_mem::stream_sync(stream)?;
            buf
        } else {
            sess.alloc_buffer(0)?
        };
        let d_zero_ids = sess.alloc_zeroed(
            if resolved.has_attn_res {
                max_step_tokens * 4
            } else {
                0
            },
            stream,
        )?;
        let d_tau_fp32 = sess.alloc_buffer(if resolved.meta.log_scaling_n_floor > 0 {
            max_step_tokens * 4
        } else {
            0
        })?;
        let d_sconv_dyn = sess.alloc_buffer(if resolved.has_dynamic_sconv {
            max_step_tokens * (local_kv_heads as usize) * 8 * 2
        } else {
            0
        })?;
        let gate_rank = resolved
            .loop_cfg
            .as_ref()
            .map_or(0, |lc| lc.gate_rank as usize);
        // Sub-step 1B (ref only): resolve the loop-blend mode before scratch allocation so
        // each mode allocates only its own buffer layout (a fallback never reads the other
        // mode's buffers). `1A+ref` is bitwise-identical to legacy and strictly faster, so
        // `ref` is auto-enabled whenever the post-KV-arena VRAM headroom covers its extra
        // scratch plus a safety margin; a failed device query fails closed to `legacy`.
        // `ref` reuses existing C ABI entry points, so this is ABI-neutral.
        let free_vram_bytes = onecat_ops::device_query(sess.device_id())
            .ok()
            .map(|info| info.free_vram_bytes);
        let requested_loop_mode = if has_loop {
            resolve_loop_blend_mode_auto(
                free_vram_bytes,
                hidden_buf_bytes,
                max_step_tokens,
                gate_rank,
            )
        } else {
            LoopBlendMode::Legacy
        };
        let loop_blend_mode =
            effective_loop_blend_mode(has_loop, requested_loop_mode, hidden_size, gate_rank);
        let blend_plan = loop_blend_buffer_plan(has_loop, loop_blend_mode, hidden_buf_bytes);
        let d_ctrl_pair = sess.alloc_buffer(blend_plan.pair_bytes)?;
        let d_ctrl_mid = sess.alloc_buffer(if has_loop {
            max_step_tokens * gate_rank * blend_plan.mid_streams * 2
        } else {
            0
        })?;
        let d_ctrl_gf = sess.alloc_buffer(blend_plan.gf_bytes)?;
        let loop_blend_mid_bytes = d_ctrl_mid.len();
        let loop_blend_scratch_bytes =
            blend_plan.pair_bytes + loop_blend_mid_bytes + blend_plan.gf_bytes;

        let d_rel_k_in = sess.alloc_buffer(
            if resolved.has_separate_qkv_norms && attn_res_stack.is_none() {
                hidden_buf_bytes
            } else {
                0
            },
        )?;
        let d_rel_v_in = sess.alloc_buffer(
            if resolved.has_separate_qkv_norms && attn_res_stack.is_none() {
                hidden_buf_bytes
            } else {
                0
            },
        )?;
        let d_rel_r = sess.alloc_buffer(if resolved.has_rel_r {
            max_step_tokens * ((local_q_heads * resolved.meta.d_rel) as usize) * 2
        } else {
            0
        })?;
        let d_rel_sink = sess.alloc_buffer(if resolved.has_rel_sink {
            max_step_tokens * (local_q_heads as usize) * 2
        } else {
            0
        })?;

        let d_sconv_in = sess.alloc_buffer(max_step_tokens * sconv_cols * 2)?;
        let d_sconv_out = sess.alloc_buffer(max_step_tokens * sconv_cols * 2)?;
        let d_sconv_gate = sess.alloc_buffer(if resolved.has_sconv_gate {
            max_step_tokens * sconv_cols * 2
        } else {
            0
        })?;
        let d_fused_proj = sess.alloc_buffer(max_step_tokens * fused_cols * 2)?;
        let d_q = sess.alloc_buffer(if total_attn_kv_layers > 0 {
            max_step_tokens * q_dim_local * 2
        } else {
            0
        })?;
        let d_gate = sess.alloc_buffer(if resolved.has_output_gate {
            max_step_tokens * q_dim_local * 2
        } else {
            0
        })?;
        let d_k = sess.alloc_buffer(if total_attn_kv_layers > 0 {
            max_step_tokens * kv_dim_local * 2
        } else {
            0
        })?;
        let d_v = sess.alloc_buffer(if total_attn_kv_layers > 0 {
            max_step_tokens * kv_dim_local * 2
        } else {
            0
        })?;
        let d_attn_out = sess.alloc_buffer(if total_attn_kv_layers > 0 {
            max_step_tokens * q_dim_local * 2
        } else {
            0
        })?;
        let d_gate_up = sess.alloc_buffer(if resolved.needs_dense_mlp_bufs {
            max_step_tokens * (2 * inter_local as usize) * 2
        } else {
            0
        })?;
        let d_mlp_mid = sess.alloc_buffer(if resolved.needs_dense_mlp_bufs {
            max_step_tokens * (inter_local as usize) * 2
        } else {
            0
        })?;
        let d_mlp_aux = sess.alloc_buffer(if resolved.needs_mlp_aux {
            max_step_tokens * (inter_local as usize) * 2
        } else {
            0
        })?;

        let has_moe = resolved.max_moe_experts > 0;
        let d_router_logits = sess.alloc_buffer(if has_moe {
            max_step_tokens * (resolved.max_moe_experts as usize) * 4
        } else {
            0
        })?;
        let d_expert_ids = sess.alloc_buffer(if has_moe {
            max_step_tokens * (resolved.max_moe_top_k as usize) * 4
        } else {
            0
        })?;
        let d_expert_weights = sess.alloc_buffer(if has_moe {
            max_step_tokens * (resolved.max_moe_top_k as usize) * 4
        } else {
            0
        })?;
        let d_moe_out = sess.alloc_buffer(if has_moe { hidden_buf_bytes } else { 0 })?;

        let largest_n = (2 * inter_local as usize)
            .max(2 * q_dim_local + 2 * kv_dim_local)
            .max(2 * sconv_cols)
            .max(hidden_size as usize);
        let largest_weight_fp16 = largest_n * (hidden_size as usize) * 2;
        let moe_ws = if has_moe {
            let tk = max_step_tokens * (resolved.max_moe_top_k as usize);
            tk * (2 * inter_local as usize) * 2 + tk * (hidden_size as usize) * 2 + 16 * 1024 * 1024
        } else {
            0
        };
        let prefill_ws =
            (largest_weight_fp16 + max_step_tokens * (2 * inter_local as usize) * 2 + 4096)
                .max(moe_ws);
        let workspace_bytes = prefill_ws.saturating_add(4 * 1024 * 1024).max(if has_moe {
            128 * 1024 * 1024
        } else {
            64 * 1024 * 1024
        });
        let d_workspace = sess.alloc_buffer(workspace_bytes)?;

        ops_mem::stream_sync(stream)?;

        // Sub-step 1A/1B scratch budget: make the allocated loop-blend and batched
        // pass-message scratch plus the post-load KV capacity explicit per rank so the
        // memory cost of `ref` + 1A is observable on every serving profile.
        let pass_messages_scratch_bytes = attn_res_stack
            .as_ref()
            .map_or(0, |s| s.d_pass_messages_f32.len());
        let pass_messages_max_tokens = attn_res_stack
            .as_ref()
            .map_or(0, |s| s.pass_messages_max_tokens);

        info!(
            rank,
            layers = num_layers,
            visits = num_layer_visits,
            kv_layers = num_kv_layers,
            sconv_ops = num_sconv_ops,
            has_loop,
            has_rel_attn = resolved.has_rel_attn,
            has_attn_res_stack = attn_res_stack.is_some(),
            loop_blend_mode_requested = ?requested_loop_mode,
            loop_blend_mode_resolved = ?loop_blend_mode,
            loop_blend_free_vram_bytes = ?free_vram_bytes,
            loop_blend_scratch_bytes,
            pass_messages_max_tokens,
            pass_messages_scratch_bytes,
            moe_experts = resolved.max_moe_experts,
            moe_top_k = resolved.max_moe_top_k,
            unpadded_vocab_size,
            softcap = resolved.meta.final_logit_softcapping,
            has_vision = vision.has_vision(),
            dspark_k,
            ngram_k,
            usable_kv_blocks = kv_arena.usable_blocks,
            global_kv_layers = num_kv_layers,
            swa_kv_layers = num_swa_kv_layers,
            swa_ring_blocks,
            swa_active_rings = num_swa_active_rings,
            swa_fixed_mb = swa_fixed_bytes / (1024 * 1024),
            usable_state_slots,
            num_prefix_state_slots,
            lm_head_sharded = lm_head.is_sharded(),
            workspace_mb = workspace_bytes / (1024 * 1024),
            "initialized Inkling2Rank"
        );

        let (mrope_section, mrope_interleaved) = resolve_mrope_config(
            &format!("{} {}", model_cfg.architecture, model_cfg.model_type),
            rotary_dim as usize,
            model_cfg.mrope_section,
            model_cfg.mrope_interleaved,
        );

        Ok(Self {
            _arena: arena,
            rank,
            tp_size,
            accel,
            vocab_size,
            unpadded_vocab_size,
            hidden_size,
            inter_local,
            local_q_heads,
            local_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta: model_cfg.rope_theta as f32,
            mrope_section,
            mrope_interleaved,
            rms_eps: model_cfg.rms_norm_eps,
            gemma_rms_norm: model_cfg.gemma_rms_norm,
            has_attn_res: resolved.has_attn_res,
            attn_res_block_size: resolved.attn_res_block_size,
            num_layer_visits,
            use_value_norm_no_gamma: resolved.meta.use_value_norm_no_gamma,
            log_scaling_n_floor: resolved.meta.log_scaling_n_floor,
            log_scaling_alpha: resolved.meta.log_scaling_alpha,
            qk_l2_clip_threshold: resolved.meta.qk_l2_clip_threshold,
            rel_l2_clip_threshold: resolved.meta.rel_l2_clip_threshold,
            final_logit_softcapping: resolved.meta.final_logit_softcapping,
            graph_max_kv_len,
            usable_state_slots,
            dummy_state_slot,
            num_prefix_state_slots,
            embed_tokens: resolved.embed_tokens,
            embed_norm: resolved.embed_norm,
            final_norm: resolved.final_norm,
            final_attn_res: resolved.final_attn_res,
            loop_cfg: resolved.loop_cfg,
            layers: resolved.layers,
            cos_sin_cache,
            kv_arena,
            swa_ring,
            step_io,
            lm_head,
            vision,
            attn_res_stack,
            dspark,
            ngram_drafter,
            sconv_states,
            d_unit_q_start,
            d_verify_out_slots,
            d_hidden,
            d_residual,
            d_block_anchor,
            d_blend_tmp,
            d_alpha_raw,
            d_alpha,
            d_ones,
            d_zero_ids,
            d_tau_fp32,
            d_sconv_dyn,
            d_ctrl_pair,
            d_ctrl_mid,
            d_ctrl_gf,
            loop_blend_mode,
            d_rel_k_in,
            d_rel_v_in,
            d_rel_r,
            d_rel_sink,
            d_sconv_in,
            d_sconv_out,
            d_sconv_gate,
            d_fused_proj,
            d_q,
            d_gate,
            d_k,
            d_v,
            d_attn_out,
            d_gate_up,
            d_mlp_mid,
            d_mlp_aux,
            d_router_logits,
            d_expert_ids,
            d_expert_weights,
            d_moe_out,
            d_workspace,
        })
    }
}
