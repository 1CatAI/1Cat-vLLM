// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Production Qwen3.5 / Qwen3.8 Hybrid Dense Rank Model Runner.
//
// Built on shared `blocks::{PagedKvArena, HybridGdnPool, StepDeviceStaging, UnifiedLmHead, VisionBridge}`:
//   - 64 layers (48 Gated DeltaNet linear_attention + 16 Full GQA every 4th layer: 3,7,11,...,63)
//   - GemmaRMSNorm (1 + w) on layer/QK/final/MTP norms; standard RMSNormGated (w * SiLU(z)) on GDN
//   - NVFP4 QPN2-EX + K16 twins + DirectPush mailbox + 3-in-1 fused GDN verify + deferred replay
//   - Lossless `BoundedW8A8` Target Verify + `HotVocabNvfp4` MTP draft + full MTP-4 CUDA super-graphs
//   - Pure-SM70 Vision Tower via `VisionBridge` + zero runtime cudaMalloc.

mod buffers;
mod layers;
mod layers_attn;
mod mtp_exec;
mod mtp_layer;
mod mtp_round;
mod ops_helpers;
mod prefill_lane;
mod runner;
mod types;
mod weights;

use std::sync::Arc;

use anyhow::Result;
use onecat_ops::attention as ops_attention;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::{
    AccelDecision, AccelerationProfile, ModelConfig, SM70ExecutionPlan, SpecAccelPolicy,
};
use onecat_vision::resolve_mrope_config;
use onecat_weights::WeightArena;
use tracing::info;

use crate::blocks::dflash2::{
    DFlash2DraftHeadMode, DFlash2HostConfig, SharedDFlash2Engine, detect_dflash2_meta,
};
use crate::blocks::{
    GdnPoolConfig, HybridGdnPool, LmHeadConfig, LmHeadWeight, PagedKvArena, StepDeviceStaging,
    StepStagingConfig, UnifiedLmHead, VisionBridge, resolve_max_batch,
};

use self::buffers::{
    MtpAllocParams, budget_kv_blocks_for_dflash2, compute_qwen35_gdn_and_prefix_budget,
    compute_qwen35_spec_gdn_sizing, init_mtp_runner_state,
};
use self::types::{MtpRunnerState, Qwen35ExecView, Qwen35Scratch, Qwen35Shared};
use self::weights::{prepack_qwen35_fp8_weights_in_place, resolve_weights};

pub struct Qwen35DenseRank {
    lora: crate::blocks::lora::LoraPool,
    shared: Arc<Qwen35Shared>,
    scratch: Qwen35Scratch,
    pub(super) accel: AccelerationProfile,

    // Main-path private runtime staging, LM head, and vision bridge
    pub(super) step_io: StepDeviceStaging,
    pub(super) lm_head: UnifiedLmHead,
    pub(super) vision: VisionBridge,

    // Optional MTP k=1..4 OR DFlash2-7 parallel-block speculative decoding state
    mtp: Option<MtpRunnerState>,
    pub(super) dflash2: Option<SharedDFlash2Engine>,
    pub(super) spec_timer: crate::blocks::SpecGpuTimer,
    pub(super) last_spec_fused: bool,
    pub(super) capture_spec_k: usize,
    pub(super) has_rope_pos_delta: bool,
}

impl Qwen35DenseRank {
    #[inline]
    fn exec_view(&self) -> Qwen35ExecView<'_> {
        Qwen35ExecView {
            shared: &self.shared,
            scratch: &self.scratch,
            has_active_mrope: self.step_io.has_active_mrope,
            mrope_positions_ptr: self.step_io.mrope_positions_ptr(),
            vision: Some(&self.vision),
            lora: Some(&self.lora),
            df_aux_taps: self.dflash2.as_ref().map(|df| df.d_aux_taps.as_slice()),
            allow_verify_gdn_3in1: true,
        }
    }
    #[inline]
    pub(super) fn max_spec_steps(&self) -> usize {
        self.dflash2.as_ref().map_or_else(
            || self.mtp.as_ref().map_or(0, |m| m.steps),
            |df| df.max_steps(),
        )
    }

    #[inline]
    pub(super) fn active_capture_k(&self) -> usize {
        let max_k = self.max_spec_steps();
        if max_k == 0 {
            0
        } else {
            self.capture_spec_k.clamp(1, max_k)
        }
    }
    #[inline]
    fn mtp_ref(&self) -> Result<&MtpRunnerState> {
        self.mtp
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Qwen35 MTP state not initialized"))
    }

    #[inline]
    fn mtp_mut(&mut self) -> Result<&mut MtpRunnerState> {
        self.mtp
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Qwen35 MTP state not initialized"))
    }

    #[inline]
    pub(super) fn dflash2_ref(&self) -> Result<&SharedDFlash2Engine> {
        self.dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Qwen35 DFlash2 state not initialized"))
    }

    pub(super) fn flush_pending_gdn_replays(
        &mut self,
        sess: &Session,
        log_slots: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let pending = self.shared.gdn_pool.take_pending_replays_shared(log_slots);
        if pending.is_empty() {
            return Ok(());
        }
        let n = pending.len();
        let mut pairs = Vec::with_capacity(n);
        for (i, &(phys, rlen, rmap)) in pending.iter().enumerate() {
            self.step_io.h_pad_state_slots[i] = phys;
            pairs.push((rlen, rmap));
        }
        self.step_io
            .d_state_slots
            .copy_from_host_slice(&self.step_io.h_pad_state_slots[..n], stream)?;
        let Some((d_rlen, d_rmap)) = self
            .shared
            .gdn_pool
            .upload_replay_meta_pairs(&pairs, stream)?
        else {
            return Ok(());
        };
        self.shared.gdn_pool.launch_replay_flush(
            sess,
            DevicePtr::from_buf(&self.step_io.d_state_slots),
            d_rlen,
            d_rmap,
            n as i32,
            self.shared.rms_eps,
            stream,
        )
    }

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
        let inter_local = (model_cfg.intermediate_size / tp_size) as i32;
        let local_q_heads = (model_cfg.num_attention_heads / tp_size) as i32;
        let local_kv_heads = (model_cfg.num_key_value_heads / tp_size).max(1) as i32;
        let head_dim = model_cfg.head_dim as i32;
        let rotary_dim = model_cfg.rotary_dim as i32;
        let block_size = plan.block_size as i32;

        let gdn_k_heads_local = (model_cfg.linear_num_key_heads / tp_size) as i32;
        let gdn_v_heads_local = (model_cfg.linear_num_value_heads / tp_size) as i32;
        let gdn_k_head_dim = model_cfg.linear_key_head_dim as i32;
        let gdn_v_head_dim = model_cfg.linear_value_head_dim as i32;
        let gdn_conv_kernel = model_cfg.linear_conv_kernel_dim as i32;

        // 1. Bind all weights from WeightArena
        let mut resolved = resolve_weights(&arena, model_cfg, plan, rank)?;
        let stream = sess.compute_stream();
        // Detect DFlash2 sidecar whenever speculative decoding isn't disabled (`--mtp-steps 0`),
        // including dense/GGUF checkpoints with `mtp_num_hidden_layers == 0`.
        let spec_requested = plan.mtp_steps > 0 || plan.accel.spec_draft_steps > 0;
        let df_meta_early = if spec_requested {
            detect_dflash2_meta(&arena, stream)?
        } else {
            None
        };
        let dflash2_enabled = df_meta_early.is_some();
        let mtp_enabled = !dflash2_enabled && resolved.mtp_weights.is_some();
        let spec_enabled = mtp_enabled || dflash2_enabled;
        let mtp_steps = if let Some(ref df_meta) = df_meta_early {
            df_meta
                .max_steps()
                .min(plan.mtp_steps.max(plan.accel.spec_draft_steps))
        } else if mtp_enabled {
            plan.mtp_steps
        } else {
            0
        };
        let num_kv_layers = resolved.num_kv_layers;
        let num_gdn_layers = resolved.num_gdn_layers;

        // 2. Initialize FP64-computed RoPE cos/sin cache on GPU
        let max_pos = plan.max_context.max(1024);
        let cos_sin_cache =
            sess.alloc_buffer(max_pos * (rotary_dim as usize) * std::mem::size_of::<f32>())?;
        ops_attention::rope_init_fp64_cache_ex(
            DeviceMutPtr::from_buf(&cos_sin_cache),
            max_pos as i32,
            rotary_dim,
            model_cfg.rope_theta,
            model_cfg.yarn_factor,
            model_cfg.yarn_original_max_position_embeddings as i32,
            stream,
        )?;

        // 3. Allocate shared PagedKvArena & HybridGdnPool (C=16 safe GDN sizing + DFlash2 VRAM budget)
        // On tighter 16 GB V100 GPUs, automatically step `mtp_max_batch` down (16 -> 8 -> 4 -> 2 -> 1)
        // when the speculative GDN slot pool would starve KV cache below the requested context window.
        let max_batch = resolve_max_batch(plan);
        let min_target_kv_blocks = (plan.max_context / (block_size as usize)).clamp(64, 2048);
        let init_mtp_mb = if mtp_enabled && !dflash2_enabled {
            max_batch.clamp(1, 32)
        } else if spec_enabled {
            max_batch.clamp(1, 16)
        } else {
            0
        };
        let replay_eligible = crate::blocks::gdn_pool::verify_replay_dims_eligible(
            num_gdn_layers,
            gdn_k_head_dim,
            gdn_v_head_dim,
            gdn_conv_kernel,
            gdn_v_heads_local,
            init_mtp_mb,
            mtp_steps + 1,
        );
        let lane_extra_gdn_slots = if plan.prefill_lane.enabled {
            plan.prefill_lane.max_concurrent_jobs
        } else {
            0
        };
        let prefill_lane_reserve_bytes = if plan.prefill_lane.enabled {
            plan.prefill_lane.estimated_vram_reserve_bytes
        } else {
            0
        };
        let (mut mtp_max_batch, mut usable_gdn_slots, mut phys_gdn_slots) =
            compute_qwen35_spec_gdn_sizing(
                max_batch,
                spec_enabled,
                mtp_steps,
                replay_eligible,
                lane_extra_gdn_slots,
            );
        // Lift MTP-4 speculative batch cap cleanly to C=32 where VRAM allows
        // (existing KV-budget loop below steps down automatically on 16 GB GPUs).
        if mtp_enabled && !dflash2_enabled && max_batch > mtp_max_batch {
            mtp_max_batch = max_batch.min(32);
            usable_gdn_slots = buffers::compute_qwen35_logical_gdn_slots(
                max_batch,
                true,
                mtp_max_batch,
                mtp_steps,
                lane_extra_gdn_slots,
            );
            phys_gdn_slots = if replay_eligible {
                (max_batch + 4 + lane_extra_gdn_slots).min(usable_gdn_slots)
            } else {
                usable_gdn_slots
            };
        }
        let mut max_verify_tokens = mtp_max_batch * (mtp_steps + 1);
        let mut max_step_tokens = plan
            .prefill_chunk
            .max(max_batch)
            .max(max_verify_tokens)
            .max(256);
        let weight_delta = (arena.manifest.arena_bytes as usize)
            .saturating_sub(plan.vram.estimated_weights_bytes as usize);
        let multitier_graph_headroom = if spec_enabled && mtp_steps > 1 {
            48 * 1024 * 1024
        } else {
            0
        };
        let eval_kv_and_gdn_budget =
            |cur_mtp_mb: usize, cur_phys_slots: usize, cur_max_toks: usize, log: bool| {
                let df_scratch = df_meta_early.as_ref().map_or(0, |meta| {
                    meta.estimate_scratch_vram_bytes(tp_size, cur_mtp_mb, cur_max_toks)
                });
                let non_gdn_reserved = weight_delta
                    .saturating_add(df_scratch)
                    .saturating_add(multitier_graph_headroom)
                    .saturating_add(prefill_lane_reserve_bytes);
                let (extra_gdn_bytes, prefix_slots, prefix_budget_bytes) =
                    compute_qwen35_gdn_and_prefix_budget(
                        num_gdn_layers,
                        gdn_k_heads_local as usize,
                        gdn_v_heads_local as usize,
                        gdn_k_head_dim as usize,
                        gdn_v_head_dim as usize,
                        gdn_conv_kernel as usize,
                        cur_phys_slots,
                        cur_mtp_mb,
                        max_batch,
                        plan.enable_prefix_cache,
                        plan.vram.kv_cache_bytes,
                        plan.vram.gdn_state_bytes,
                        non_gdn_reserved,
                    );
                let kv_blocks = budget_kv_blocks_for_dflash2(
                    &arena,
                    plan,
                    rank,
                    tp_size,
                    num_kv_layers,
                    block_size as usize,
                    local_kv_heads as usize,
                    head_dim as usize,
                    df_meta_early.as_ref(),
                    cur_mtp_mb,
                    cur_max_toks,
                    extra_gdn_bytes,
                    multitier_graph_headroom,
                    prefill_lane_reserve_bytes,
                    prefix_slots,
                    log,
                );
                (kv_blocks, prefix_budget_bytes)
            };
        let mut total_kv_blocks =
            eval_kv_and_gdn_budget(mtp_max_batch, phys_gdn_slots, max_step_tokens, false).0;
        while spec_enabled && mtp_max_batch > 1 && total_kv_blocks < min_target_kv_blocks {
            mtp_max_batch /= 2;
            usable_gdn_slots = buffers::compute_qwen35_logical_gdn_slots(
                max_batch,
                true,
                mtp_max_batch,
                mtp_steps,
                lane_extra_gdn_slots,
            );
            phys_gdn_slots = if replay_eligible {
                (max_batch + 4 + lane_extra_gdn_slots).min(usable_gdn_slots)
            } else {
                usable_gdn_slots
            };
            max_verify_tokens = mtp_max_batch * (mtp_steps + 1);
            max_step_tokens = plan
                .prefill_chunk
                .max(max_batch)
                .max(max_verify_tokens)
                .max(256);
            total_kv_blocks =
                eval_kv_and_gdn_budget(mtp_max_batch, phys_gdn_slots, max_step_tokens, false).0;
        }
        let (total_kv_blocks, prefix_gdn_budget_bytes) =
            eval_kv_and_gdn_budget(mtp_max_batch, phys_gdn_slots, max_step_tokens, true);
        onecat_plan::VramBudget::require_blocks(
            total_kv_blocks,
            if dflash2_enabled { 32 } else { 16 },
        )?;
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

        let mut gdn_pool = HybridGdnPool::alloc(
            sess,
            &GdnPoolConfig {
                num_layers: num_gdn_layers,
                k_heads_local: gdn_k_heads_local,
                v_heads_local: gdn_v_heads_local,
                k_head_dim: gdn_k_head_dim,
                v_head_dim: gdn_v_head_dim,
                conv_kernel: gdn_conv_kernel,
                usable_slots: usable_gdn_slots,
                phys_usable_slots: phys_gdn_slots,
                enable_prefix_cache: plan.enable_prefix_cache,
                prefix_budget_bytes: prefix_gdn_budget_bytes,
            },
            stream,
        )?;
        if spec_enabled {
            gdn_pool.init_verify_replay(sess, rank, mtp_max_batch, mtp_steps + 1, true, stream)?;
        }

        // 4. Pre-allocate shared StepDeviceStaging, UnifiedLmHead, & VisionBridge
        let max_blocks_per_seq_cap = plan.max_context.div_ceil(plan.block_size) + 1;
        let graph_max_kv_len = plan.max_context.min(262_144) as i32;
        let max_logit_rows = max_batch.max(max_verify_tokens).max(1);

        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens,
                max_batch,
                max_pad_tokens: max_batch,
                max_blocks_per_seq_cap,
                dummy_kv_block: kv_arena.dummy_block,
                dummy_state_slot: gdn_pool.phys_dummy_slot,
                has_slot_mapping: true,
                has_state_slots: true,
                has_token_to_seq: false,
                has_mrope_positions: false,
            },
            stream,
        )?;

        let mut lm_head = UnifiedLmHead::new(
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
                max_full_logit_rows: max_batch,
                max_last_hidden_rows: max_batch,
                alloc_packed_argmax: true,
                alloc_verify_tokens: 0,
                lm_head_policy: plan.accel.lm_head.policy,
                top1_policy: plan.accel.lm_head_top1.policy,
                weight: LmHeadWeight::Linear(resolved.lm_head),
            },
            stream,
        )?;

        // 5. Allocate activation scratch & workspace
        let scratch = Qwen35Scratch::alloc(
            sess,
            &resolved.layers,
            hidden_size,
            inter_local,
            local_q_heads,
            local_kv_heads,
            head_dim,
            &gdn_pool,
            max_step_tokens,
            mtp_enabled,
            false,
        )?;
        let workspace_bytes = scratch.d_workspace.len();

        // 5b. Boot-time in-place FP8 -> SM70 QPN8 prepack (zero extra persistent VRAM)
        let fp8_qpn8_prepacked = prepack_qwen35_fp8_weights_in_place(
            &mut resolved.layers,
            resolved.mtp_weights.as_mut(),
            &scratch.d_workspace,
            stream,
        )?;
        if fp8_qpn8_prepacked > 0 && rank == 0 {
            info!(
                fp8_qpn8_prepacked,
                "prepacked Qwen35Dense FP8 linear weights in-place to SM70 QPN8"
            );
        }

        // 6. Allocate MTP-4 OR Shared DFlash2-7 speculative engine + BoundedW8A8 verify head
        let mtp = if mtp_enabled && let Some(weights) = resolved.mtp_weights {
            let params = MtpAllocParams {
                tp_size,
                hidden_size,
                mtp_steps,
                mtp_max_batch,
                max_batch,
                max_step_tokens,
                max_logit_rows,
                max_blocks_per_seq_cap,
                graph_max_kv_len,
                dummy_gdn_slot: gdn_pool.phys_dummy_slot,
            };
            Some(init_mtp_runner_state(
                sess,
                &kv_arena,
                weights,
                &scratch.d_workspace,
                &params,
                stream,
            )?)
        } else {
            None
        };
        let dflash2 = if let Some(ref df_meta) = df_meta_early {
            let df_host = DFlash2HostConfig {
                hidden_size,
                vocab_size,
                rms_eps: model_cfg.rms_norm_eps,
                gemma_rms_norm: model_cfg.gemma_rms_norm,
                rope_theta: model_cfg.rope_theta,
                tp_size,
                rank,
                kv_codec: plan.kv_codec,
                block_size,
                total_kv_blocks: kv_arena.total_blocks,
                max_pos,
                max_step_tokens,
                max_batch,
                max_blocks_per_seq_cap,
                dummy_kv_block: kv_arena.dummy_block,
                dummy_gdn_slot: gdn_pool.dummy_slot,
                phys_dummy_gdn_slot: gdn_pool.phys_dummy_slot,
                df_max_batch: mtp_max_batch,
                df_steps: mtp_steps,
                target_layer_ids: None,
                mask_token_id: None,
                draft_head_mode: DFlash2DraftHeadMode::HotNvfp4OrFp16,
            };
            Some(SharedDFlash2Engine::init(
                sess, &arena, df_meta, df_host, stream,
            )?)
        } else {
            None
        };
        if mtp.is_some() || dflash2.is_some() {
            lm_head.init_bounded_w8a8(sess, stream)?;
        }

        let vision = VisionBridge::from_arena(sess, &arena, hidden_size, stream)?;
        ops_mem::stream_sync(stream)?;

        info!(
            rank,
            layers = resolved.layers.len(),
            gdn_layers = num_gdn_layers,
            kv_layers = num_kv_layers,
            usable_kv_blocks = kv_arena.usable_blocks,
            usable_gdn_slots = gdn_pool.usable_slots,
            prefix_gdn_slots = gdn_pool.prefix_slots,
            lm_head_sharded = lm_head.is_sharded(),
            mtp_steps,
            has_dflash2 = dflash2.is_some(),
            has_vision = vision.has_vision(),
            workspace_mb = workspace_bytes / (1024 * 1024),
            "initialized Qwen35DenseRank"
        );

        let (mrope_section, mrope_interleaved) = resolve_mrope_config(
            &format!("{} {}", model_cfg.architecture, model_cfg.model_type),
            rotary_dim as usize,
            model_cfg.mrope_section,
            model_cfg.mrope_interleaved,
        );
        let mut accel = plan.accel.clone();
        if let Some(ref df) = dflash2 {
            accel.spec_draft_steps = df.max_steps();
            if accel.spec.policy != SpecAccelPolicy::DFlash2Parallel || !accel.spec.active {
                let mode = if plan.spec_dynamic && df.max_steps() > 1 {
                    format!("dynamic K<={}", df.max_steps())
                } else {
                    format!("fixed K={}", df.max_steps())
                };
                accel.spec = AccelDecision::active(
                    SpecAccelPolicy::DFlash2Parallel,
                    format!(
                        "DFlash2-{} ({mode}) parallel block draft + {}L target verify",
                        df.max_steps(),
                        resolved.layers.len()
                    ),
                );
            }
        } else if let Some(ref m) = mtp {
            accel.spec_draft_steps = m.steps;
            if accel.spec.policy != SpecAccelPolicy::MtpAutoregressive || !accel.spec.active {
                let mode = if plan.spec_dynamic && m.steps > 1 {
                    format!("dynamic K<={}", m.steps)
                } else {
                    format!("fixed K={}", m.steps)
                };
                accel.spec = AccelDecision::active(
                    SpecAccelPolicy::MtpAutoregressive,
                    format!(
                        "native MTP-{} ({mode}) autoregressive draft + 3-in-1 GDN verify ({}L)",
                        m.steps,
                        resolved.layers.len()
                    ),
                );
            }
        } else if accel.spec.policy == SpecAccelPolicy::DFlash2Parallel
            || accel.spec.policy == SpecAccelPolicy::MtpAutoregressive
        {
            accel.spec = AccelDecision::fallback(
                SpecAccelPolicy::None,
                "DFlash2/MTP drafter weights absent or mtp_steps=0",
            );
            accel.spec_draft_steps = 0;
        }

        let dflash2_shared = dflash2.as_ref().map(SharedDFlash2Engine::shared);
        let mtp_shared = mtp.as_ref().map(|m| Arc::clone(&m.shared));
        let max_lane_seqs = plan.prefill_lane.max_concurrent_jobs.max(4);
        let shared = Arc::new(Qwen35Shared {
            _arena: arena,
            rank,
            tp_size,
            vocab_size,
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
            graph_max_kv_len,
            max_blocks_per_seq_cap,
            max_lane_seqs,
            embed_tokens: resolved.embed_tokens,
            final_norm: resolved.final_norm,
            layers: resolved.layers,
            cos_sin_cache,
            kv_arena,
            gdn_pool,
            dflash2_shared,
            mtp_shared,
        });

        Ok(Self {
            lora: Default::default(),
            shared,
            scratch,
            accel,
            step_io,
            lm_head,
            vision,
            capture_spec_k: dflash2
                .as_ref()
                .map_or_else(|| mtp.as_ref().map_or(0, |m| m.steps), |df| df.max_steps()),
            mtp,
            dflash2,
            spec_timer: crate::blocks::SpecGpuTimer::default(),
            last_spec_fused: false,
            has_rope_pos_delta: false,
        })
    }
}
