// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Production Muse-Glimmer 1.5 Rank Model Runner (NVFP4 & BF16->FP16 + DFlash-2).
//
// Zero unsafe. Zero production `.unwrap()/.expect()`.

mod dflash2;
mod layers;
mod runner;
mod types;

use std::fs;
use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::attention as ops_attention;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session, device_query};
use onecat_plan::{
    AccelerationProfile, CommAccelPolicy, ModelConfig, SM70ExecutionPlan, VramBudget,
};
use onecat_weights::{
    MuseGlimmerPackMeta, WeightArena, muse_glimmer_padded_vocab, parse_muse_glimmer_meta,
};
use serde_json::Value;
use tracing::info;

use crate::LinearWeight;
use crate::blocks::dflash2::{
    DFlash2DraftHeadMode, DFlash2HostConfig, DFlash2Meta, SharedDFlash2Engine, detect_dflash2_meta,
};
use crate::blocks::{
    ForwardOutcome, LmHeadConfig, LmHeadWeight, PagedKvArena, StepCancelContext, StepDeviceStaging,
    StepStagingConfig, UnifiedLmHead, resolve_max_batch,
};

use self::layers::forward_backbone;
pub use self::types::muse_glimmer_spec_widths_for_bucket;
use self::types::{MuseGlimmerLayerWeights, MuseGlimmerScratch, MuseGlimmerShared, StepPtrs};

const FP16_ONE_BITS: u16 = 0x3C00;
const DFLASH2_MAX_BATCH_CAP: usize = 32;
const DFLASH2_MAX_STEPS_CAP: usize = 7;

pub struct MuseGlimmerRank {
    shared: Arc<MuseGlimmerShared>,
    scratch: MuseGlimmerScratch,
    accel: AccelerationProfile,
    step_io: StepDeviceStaging,
    lm_head: UnifiedLmHead,
    lm_head_scaled_in_weight: bool,
    max_batch: usize,
    dflash2: Option<SharedDFlash2Engine>,
    capture_spec_k: usize,
    has_rope_pos_delta: bool,
}

impl MuseGlimmerRank {
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        let stream = sess.compute_stream();
        let tp = plan.tp_size.max(1);
        let meta = load_or_fallback_meta(&arena, model_cfg, tp, stream)?;

        let vocab_size = meta.vocab_size as i32;
        let unpadded_vocab_size = meta.unpadded_vocab_size as i32;
        let hidden_size = meta.hidden_size as i32;
        let inter_local = (meta.intermediate_size / tp) as i32;
        let local_q_heads = (meta.num_attention_heads / tp) as i32;
        let local_kv_heads = (meta.num_key_value_heads / tp).max(1) as i32;
        let head_dim = meta.head_dim as i32;
        let block_size = plan.block_size.max(1);

        let (_, embed_raw) = arena.get("embed_tokens.weight")?;
        let (_, norm_raw) = arena.get("norm.weight")?;
        let mut layers = Vec::with_capacity(meta.num_hidden_layers);
        for i in 0..meta.num_hidden_layers {
            let p = format!("layers.{i}");
            let is_sliding = meta.layer_is_sliding.get(i).copied().unwrap_or(false);
            let use_rope = meta.layer_use_rope.get(i).copied().unwrap_or(is_sliding);
            layers.push(MuseGlimmerLayerWeights {
                input_layernorm: DevicePtr::from_raw(
                    arena.get(&format!("{p}.input_layernorm.weight"))?.1,
                ),
                post_attention_layernorm: DevicePtr::from_raw(
                    arena
                        .get(&format!("{p}.post_attention_layernorm.weight"))?
                        .1,
                ),
                pre_feedforward_layernorm: DevicePtr::from_raw(
                    arena
                        .get(&format!("{p}.pre_feedforward_layernorm.weight"))?
                        .1,
                ),
                post_feedforward_layernorm: DevicePtr::from_raw(
                    arena
                        .get(&format!("{p}.post_feedforward_layernorm.weight"))?
                        .1,
                ),
                qkvg_proj: LinearWeight::resolve(&arena, &format!("{p}.self_attn.qkvg_proj"))?,
                o_proj: LinearWeight::resolve(&arena, &format!("{p}.self_attn.o_proj"))?,
                mlp_gate_up_proj: LinearWeight::resolve(&arena, &format!("{p}.mlp.gate_up_proj"))?,
                mlp_down_proj: LinearWeight::resolve(&arena, &format!("{p}.mlp.down_proj"))?,
                sliding_window: if is_sliding {
                    meta.sliding_window as i32
                } else {
                    0
                },
                rotary_dim: if use_rope { head_dim } else { 0 },
            });
        }

        let mut lm_w = LinearWeight::resolve(&arena, "lm_head")?;
        let lm_local = lm_w.out_features();
        let lm_sharded = tp > 1 && lm_local * (tp as i32) == vocab_size;
        let lm_offset = if lm_sharded {
            (rank as i32) * lm_local
        } else {
            0
        };
        let mult = meta.output_multiplier;
        let lm_head_scaled_in_weight = if (mult - 1.0).abs() > 1e-6 && mult > 0.0 {
            match lm_w {
                LinearWeight::Nvfp4 {
                    ref mut global_scale,
                    ..
                } => {
                    *global_scale *= mult;
                    true
                }
                // `pack_muse_glimmer` folds `output_multiplier` into dense FP16 `lm_head.weight`
                // so both target logits and DFlash-2 `SpecCandidateSelector` (QPN8 top-K) see
                // identically scaled logits with zero extra runtime scaling launch.
                LinearWeight::Fp16 { .. } => true,
                _ => false,
            }
        } else {
            false
        };

        // Gate DFlash-2 strictly on `plan.mtp_steps > 0`.
        let df_meta: Option<DFlash2Meta> = if plan.mtp_steps > 0 {
            detect_dflash2_meta(&arena, stream)?
        } else {
            None
        };
        let max_batch = resolve_max_batch(plan);
        let df_steps = df_meta.as_ref().map_or(0, |dm| {
            plan.mtp_steps
                .min(DFLASH2_MAX_STEPS_CAP)
                .clamp(1, dm.max_steps())
        });
        let df_max_batch = if df_steps > 0 {
            plan.max_concurrency.clamp(1, DFLASH2_MAX_BATCH_CAP)
        } else {
            0
        };
        let max_spec_toks = df_max_batch * (df_steps + 1);
        let max_step_tokens = plan
            .prefill_chunk
            .max(max_batch)
            .max(max_spec_toks)
            .max(256);
        let max_logit_rows = max_batch.max(max_spec_toks).max(64);
        let workspace_bytes = 256 * 1024 * 1024;

        let mut lm_head = UnifiedLmHead::new(
            sess,
            LmHeadConfig {
                rank,
                tp_size: tp,
                vocab_size,
                hidden_size,
                vocab_local: lm_local,
                vocab_offset: lm_offset,
                sharded: lm_sharded,
                max_logit_rows,
                max_full_logit_rows: max_logit_rows,
                max_last_hidden_rows: max_logit_rows,
                alloc_packed_argmax: true,
                alloc_verify_tokens: 0,
                lm_head_policy: plan.accel.lm_head.policy,
                top1_policy: plan.accel.lm_head_top1.policy,
                weight: LmHeadWeight::Linear(lm_w),
            },
            stream,
        )?
        .with_unpadded_vocab_size(unpadded_vocab_size);
        if lm_head.weight.as_fp16_ptr().is_some() {
            lm_head.init_qpn8_qpn4_heads(sess, true, stream)?;
        }

        let scratch = MuseGlimmerScratch::alloc(
            sess,
            max_step_tokens,
            max_logit_rows,
            hidden_size,
            inter_local,
            local_q_heads,
            local_kv_heads,
            head_dim,
            workspace_bytes,
            stream,
        )?;

        let d_ones_h = sess.alloc_buffer((hidden_size as usize) * 2)?;
        d_ones_h.copy_from_host_slice(&vec![FP16_ONE_BITS; hidden_size as usize], stream)?;
        let d_ones_d = sess.alloc_buffer((head_dim as usize) * 2)?;
        d_ones_d.copy_from_host_slice(&vec![FP16_ONE_BITS; head_dim as usize], stream)?;

        let max_pos = plan
            .max_context
            .max(4096)
            .min(model_cfg.max_position_embeddings.max(4096));
        let cos_sin_cache = sess.alloc_buffer(max_pos * (head_dim as usize) * 4)?;
        ops_attention::rope_init_fp64_cache(
            DeviceMutPtr::from_buf(&cos_sin_cache),
            max_pos as i32,
            head_dim,
            meta.rope_theta,
            1.0,
            stream,
        )?;

        let total_kv_blocks = budget_shared_kv_blocks(
            sess,
            &arena,
            plan,
            tp,
            meta.num_hidden_layers,
            block_size,
            local_kv_heads as usize,
            head_dim as usize,
            df_meta.as_ref(),
            df_max_batch,
            max_step_tokens,
        )?;
        let kv_arena = PagedKvArena::alloc(
            sess,
            meta.num_hidden_layers,
            total_kv_blocks,
            block_size,
            local_kv_heads as usize,
            head_dim as usize,
            plan.kv_codec,
            stream,
        )?;

        let max_kv_tokens = kv_arena.usable_blocks * block_size;
        let graph_max_kv_len = max_kv_tokens.min(max_pos).max(block_size) as i32;
        let max_blocks_per_seq_cap = (graph_max_kv_len as usize).div_ceil(block_size).max(1);

        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens,
                max_batch,
                max_pad_tokens: max_batch.max(max_spec_toks),
                max_blocks_per_seq_cap,
                dummy_kv_block: kv_arena.dummy_block,
                dummy_state_slot: 0,
                has_slot_mapping: true,
                has_state_slots: false,
                has_token_to_seq: false,
                has_mrope_positions: false,
            },
            stream,
        )?;

        let dflash2 = if let Some(ref dm) = df_meta {
            Some(SharedDFlash2Engine::init(
                sess,
                &arena,
                dm,
                DFlash2HostConfig {
                    hidden_size,
                    vocab_size,
                    rms_eps: meta.rms_norm_eps,
                    gemma_rms_norm: false,
                    rope_theta: meta.rope_theta,
                    tp_size: tp,
                    rank,
                    kv_codec: plan.kv_codec,
                    block_size: block_size as i32,
                    total_kv_blocks,
                    max_pos,
                    max_step_tokens,
                    max_batch,
                    max_blocks_per_seq_cap,
                    dummy_kv_block: kv_arena.dummy_block,
                    dummy_gdn_slot: 0,
                    phys_dummy_gdn_slot: 0,
                    df_max_batch,
                    df_steps,
                    target_layer_ids: None,
                    mask_token_id: None,
                    draft_head_mode: DFlash2DraftHeadMode::QpnOrCertify,
                },
                stream,
            )?)
        } else {
            None
        };

        ops_mem::stream_sync(stream)?;
        let use_direct_push =
            plan.accel.comm.policy == CommAccelPolicy::DirectPushArRmsNorm && tp > 1;
        let softmax_scale = meta.qk_scale_factor / (head_dim as f32).sqrt();
        if rank == 0 {
            info!(
                tp,
                layers = meta.num_hidden_layers,
                hidden_size,
                vocab_size,
                unpadded_vocab_size,
                local_q_heads,
                local_kv_heads,
                nvfp4 = meta.is_nvfp4,
                direct_push = use_direct_push,
                usable_kv_blocks = kv_arena.usable_blocks,
                graph_max_kv_len,
                dflash2_steps = df_steps,
                dflash2_selector = dflash2
                    .as_ref()
                    .is_some_and(|d| d.candidate_selector.is_some()),
                "initialized MuseGlimmerRank runner"
            );
        }

        let shared = Arc::new(MuseGlimmerShared {
            _arena: arena,
            rank,
            tp_size: tp,
            meta,
            vocab_size,
            hidden_size,
            inter_local,
            local_q_heads,
            local_kv_heads,
            head_dim,
            softmax_scale,
            embed_tokens: DevicePtr::from_raw(embed_raw),
            final_norm: DevicePtr::from_raw(norm_raw),
            layers,
            cos_sin_cache,
            d_ones_h,
            d_ones_d,
            kv_arena,
            graph_max_kv_len,
            use_direct_push,
        });
        Ok(Self {
            shared,
            scratch,
            accel: plan.accel.clone(),
            step_io,
            lm_head,
            lm_head_scaled_in_weight,
            max_batch,
            dflash2,
            capture_spec_k: df_steps,
            has_rope_pos_delta: false,
        })
    }

    /// Applies `output_multiplier` (for unscaled FP16 `lm_head`), projects logits, and applies
    /// exact `final_logit_softcapping` + unpadded vocabulary tail mask.
    pub(super) fn project_exact_logits(
        &self,
        sess: &Session,
        lm_input: DevicePtr,
        num_rows: i32,
        run_local_argmax: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if num_rows <= 0 || (!self.lm_head.is_sharded() && self.shared.rank != 0) {
            return Ok(());
        }
        let mult = self.shared.meta.output_multiplier;
        let scaled_in = if !self.lm_head_scaled_in_weight && (mult - 1.0).abs() > 1e-6 && mult > 0.0
        {
            let h = self.shared.hidden_size;
            let bytes = (num_rows as usize) * (h as usize) * 2;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.scratch.d_lm_scaled),
                lm_input,
                bytes,
                stream,
            )?;
            ops_spec::spec_scale_rows_fp16(
                DeviceMutPtr::from_buf(&self.scratch.d_lm_scaled),
                DevicePtr::from_buf(&self.scratch.d_ones_f32),
                num_rows,
                h,
                1.0 / mult,
                stream,
            )?;
            DevicePtr::from_buf(&self.scratch.d_lm_scaled)
        } else {
            lm_input
        };
        self.lm_head.project_logits_only(
            sess,
            scaled_in,
            num_rows,
            DeviceMutPtr::from_buf(&self.scratch.d_workspace),
            self.scratch.d_workspace.len(),
            8,
            0,
            stream,
        )?;
        self.lm_head.apply_softcap_mask_and_local_argmax(
            num_rows,
            self.shared.meta.final_logit_softcapping,
            run_local_argmax,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_prepared_impl(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let ptrs = StepPtrs {
            token_ids: DevicePtr::from_buf(&self.step_io.d_token_ids),
            positions: DevicePtr::from_buf(&self.step_io.d_positions),
            slot_mapping: DevicePtr::from_buf(&self.step_io.d_slot_mapping),
            block_table: DevicePtr::from_buf(&self.step_io.d_block_table),
            seq_lens: DevicePtr::from_buf(&self.step_io.d_seq_lens),
            query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc),
        };
        let completed = forward_backbone(
            sess,
            comm,
            &self.shared,
            &self.scratch,
            self.dflash2.as_ref().map(|d| d.shared.as_ref()),
            self.dflash2.as_ref().map(|d| d.d_aux_taps.as_slice()),
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
            &ptrs,
            cancel,
            stream,
        )?;
        if !completed {
            return Ok(ForwardOutcome::Aborted);
        }
        let (lm_in, lm_rows) = self.lm_head.select_lm_input(
            &self.scratch.d_hidden,
            num_seqs,
            num_tokens,
            logit_token_indices,
            logit_token_indices.is_some(),
            stream,
        )?;
        self.project_exact_logits(sess, lm_in, lm_rows, true, stream)?;
        Ok(ForwardOutcome::Completed(self.lm_head.logits_ptr()))
    }
}

#[allow(clippy::too_many_arguments)]
fn budget_shared_kv_blocks(
    sess: &Session,
    arena: &WeightArena,
    plan: &SM70ExecutionPlan,
    tp: usize,
    num_layers: usize,
    block_size: usize,
    local_kv_heads: usize,
    head_dim: usize,
    df_meta: Option<&DFlash2Meta>,
    df_max_batch: usize,
    max_step_tokens: usize,
) -> Result<usize> {
    let main_data =
        (block_size * local_kv_heads * head_dim * plan.kv_codec.bytes_per_elem_x2()) / 2;
    let main_scale = if plan.kv_codec.has_scales() {
        block_size * local_kv_heads * std::mem::size_of::<f32>()
    } else {
        0
    };
    let main_per_blk = (num_layers * 2 * (main_data + main_scale)).max(1);
    let (df_per_blk, df_scratch) = match df_meta {
        Some(dm) => (
            dm.kv_bytes_per_block(tp, block_size, plan.kv_codec),
            dm.estimate_scratch_vram_bytes(tp, df_max_batch, max_step_tokens),
        ),
        None => (0, 0),
    };
    let per_blk = main_per_blk + df_per_blk;
    let free_now = device_query(sess.device_id())
        .map_or(plan.vram.kv_cache_bytes, |q| q.free_vram_bytes) as usize;
    let graph_headroom = if df_meta.is_some() && plan.enable_cudagraph {
        1024 * 1024 * 1024
    } else if plan.enable_cudagraph {
        512 * 1024 * 1024
    } else {
        256 * 1024 * 1024
    };
    let weight_delta = (arena.manifest.arena_bytes as usize)
        .saturating_sub(plan.vram.estimated_weights_bytes as usize);
    let plan_budget = (plan.vram.kv_cache_bytes as usize)
        .saturating_sub(weight_delta)
        .saturating_sub(df_scratch)
        .saturating_sub(graph_headroom);
    let live_budget = free_now
        .saturating_sub(df_scratch)
        .saturating_sub(graph_headroom);
    let usable_bytes = plan_budget.min(live_budget);
    let blocks = (usable_bytes / per_blk).min(plan.vram.num_kv_blocks.max(1));
    VramBudget::require_blocks(blocks, 2)?;
    Ok(blocks)
}

fn load_or_fallback_meta(
    arena: &WeightArena,
    cfg: &ModelConfig,
    tp: usize,
    stream: OnecatStream,
) -> Result<MuseGlimmerPackMeta> {
    if let Some((desc, ptr)) = arena.get_opt("muse_glimmer.meta_json") {
        let len = desc.shape.first().copied().unwrap_or(0) as usize;
        if len > 0 {
            let bytes = ops_mem::read_device_vec::<u8>(DevicePtr::from_raw(ptr), len, stream)?;
            return parse_muse_glimmer_meta(&bytes);
        }
    }
    let meta_file = arena.pack_dir().join("muse_glimmer_meta.json");
    if meta_file.is_file() {
        return parse_muse_glimmer_meta(&fs::read(meta_file)?);
    }
    let cfg_path = cfg.sources.model_dir.join("config.json");
    let root: Value = if cfg_path.is_file() {
        serde_json::from_slice(&fs::read(cfg_path)?)?
    } else {
        Value::Null
    };
    let text = root.get("text_config").unwrap_or(&root);
    let opt_f = |k: &str, d: f64| text.get(k).and_then(Value::as_f64).unwrap_or(d) as f32;
    let nl = cfg.num_hidden_layers;
    if nl == 0 {
        bail!("Muse-Glimmer num_hidden_layers must be > 0");
    }
    let unpadded = cfg.unpadded_vocab_size.max(1);
    let layer_is_sliding: Vec<bool> = (0..nl).map(|i| (i + 1) % 4 != 0).collect();
    Ok(MuseGlimmerPackMeta {
        model_arch: cfg.architecture.clone(),
        vocab_size: muse_glimmer_padded_vocab(unpadded),
        unpadded_vocab_size: unpadded,
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        num_hidden_layers: nl,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        rms_norm_eps: cfg.rms_norm_eps,
        post_norm_eps: opt_f("post_norm_eps", 1e-8),
        qk_scale_factor: opt_f("qk_scale_factor", 1.0),
        output_multiplier: opt_f("output_multiplier", 1.0),
        final_logit_softcapping: opt_f("final_logit_softcapping", 0.0),
        sliding_window: text
            .get("sliding_window")
            .and_then(Value::as_u64)
            .unwrap_or(2048) as usize,
        rope_theta: cfg.rope_theta,
        layer_use_rope: layer_is_sliding.clone(),
        layer_is_sliding,
        lm_head_sharded: tp > 1,
        is_nvfp4: cfg.quant_scheme == onecat_plan::QuantScheme::Nvfp4,
    })
}

#[cfg(test)]
mod tests {
    use super::muse_glimmer_spec_widths_for_bucket;

    #[test]
    fn bucket_widths_scale_7_4_3_across_concurrency() {
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 1), vec![7, 4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 2), vec![7, 4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 4), vec![7, 4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 8), vec![4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 16), vec![3, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(7, 32), vec![3, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(4, 1), vec![4, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(4, 16), vec![3, 2, 1]);
        assert_eq!(muse_glimmer_spec_widths_for_bucket(2, 16), vec![2, 1]);
        assert!(muse_glimmer_spec_widths_for_bucket(0, 1).is_empty());
    }
}
