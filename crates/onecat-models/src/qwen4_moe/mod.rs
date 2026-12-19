// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Full Production Qwen4-35B-A3B-FP8 + PLE + mHC + QSA + DFlash2 Runner (safe Rust).
//
// Built on shared `blocks::{PagedKvArena, HybridGdnPool, StepDeviceStaging, UnifiedLmHead, VisionBridge, BucketedGraphRunner}`:
//   - 4-stream mHC Hyper-Connections (`hc.rs`) + 1-hop TP4 HCX NVLink P2P
//   - Layer-1 PLE Ngram Embedding with RAM-mmappable `ple_ngram_fp8.bin` (`ple.rs`)
//   - 30 GDN linear-attention layers (`gdn.rs`) + 10 QSA sparse-attention layers (`qsa.rs`)
//   - 256-choose-8 FP8 block-128 MoE + gated shared expert (`moe.rs`)
//   - Vocab-parallel `UnifiedLmHead` + QPN4/QPN8 FR-Spec argmax + DFlash2 split verify (`dflash2_*.rs`)

mod buffers;
mod dflash2_capture;
mod dflash2_ctx_kv;
mod dflash2_forward;
mod dflash2_ring;
mod dflash2_round;
mod dflash2_weights;
mod foreign_engram;
mod gdn;
mod hc;
mod hicache;
mod layers;
mod linear;
mod moe;
mod moe_fp8;
mod mtp_forward;
mod mtp_round;
mod mtp_sync;
mod mtp_weights;
mod pack;
mod ple;
mod ple_prefetch;
mod prefill_lane;
mod qsa;
mod qsa_prefill;
mod runner;
mod shared;
mod sp_hc;
mod types;
mod weights;

use std::sync::{Arc, OnceLock};

use anyhow::Result;
use onecat_ops::attention as ops_attn;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, HcPeerPool, Session};
use onecat_plan::{
    AccelDecision, AccelerationProfile, ModelConfig, SM70ExecutionPlan, SPEC_VERIFY_K_CEIL,
    SpecAccelPolicy,
};
use onecat_vision::resolve_mrope_config;
use onecat_weights::WeightArena;
use tracing::info;

pub use self::foreign_engram::set_foreign_engram_config;
use self::ple_prefetch::{
    PlePrefetchYieldGuard, decode_ple_rows_parallel, decode_ple_rows_serial, ple_ram_mode_is_anon,
    prefetch_ple_row, record_already_warm, start_ple_prefetch_if_cold,
};
pub use self::ple_prefetch::{
    PleWarmupSnapshot, join_ple_prefetch, ple_warmup_status, start_ple_prefetch_for_pack_dir,
};

use crate::blocks::{
    DcpAttentionState, LmHeadConfig, LmHeadWeight, StepDeviceStaging, StepStagingConfig,
    UnifiedLmHead, VisionBridge, resolve_max_batch, verify_replay_dims_eligible,
};

use self::buffers::{alloc_kv_and_gdn_caches, detect_moe_prepack_workspace_bytes};
use self::dflash2_weights::init_dflash2_state;
use self::foreign_engram::{ForeignEngramScratch, init_foreign_engram_state};
use self::mtp_weights::{
    Qwen4MtpState, count_mtp_layers, has_standalone_mtp_weights, init_mtp_state,
};
use self::pack::{pack_hc_and_attn_weights, prepack_moe_nvfp4, prepack_moe_qpn8};
use self::ple::init_ple_state;
use self::shared::{
    Qwen4ExecView, Qwen4Scratch, Qwen4ScratchConfig, Qwen4Shared, resolve_loaded_lm_head_decision,
};
use self::types::{DFlash2State, PleScratch};
use self::weights::{resolve_embed_and_lm_head, resolve_hc_weights, resolve_target_layers};

/// Per-rank runner for Qwen4-MoE (mHC + PLE + GDN + QSA + 256-expert FP8 MoE + DFlash2).
pub struct Qwen4MoeRank {
    shared: Arc<Qwen4Shared>,
    scratch: Qwen4Scratch,
    pub(super) accel: AccelerationProfile,

    pub(super) dcp: Option<DcpAttentionState>,
    pub(super) step_io: StepDeviceStaging,
    pub(super) lm_head: UnifiedLmHead,
    pub(super) vision: VisionBridge,
    pub(super) hc_peer_pool: OnceLock<Option<HcPeerPool>>,

    ple_scratch: Option<PleScratch>,
    foreign_engram_scratch: Option<ForeignEngramScratch>,
    dflash2: Option<DFlash2State>,
    mtp: Option<Qwen4MtpState>,
    pub(super) spec_timer: crate::blocks::SpecGpuTimer,
    pub(super) capture_spec_k: usize,

    // Qwen4-specific step buffers beyond StepDeviceStaging (QSA cblocks + physical GDN slots + VLM RoPE pos)
    pub(super) d_seq_lens_cblocks: DeviceBuffer,
    pub(super) d_gdn_state_slots: DeviceBuffer,
    pub(super) d_rope_positions: DeviceBuffer,
    pub(super) h_rope_positions: Vec<i32>,
    pub(super) has_rope_pos_delta: bool,

    pub(super) h_seq_lens_cblocks: Vec<i32>,
    pub(super) h_pad_seq_lens_cb: Vec<i32>,
    pub(super) h_pad_gdn_state_slots: Vec<i32>,
}

impl Qwen4MoeRank {
    #[inline]
    fn exec_view(&self, sp_hc_graph_safe: bool) -> Qwen4ExecView<'_> {
        Qwen4ExecView {
            shared: &self.shared,
            scratch: &self.scratch,
            dcp: self.dcp.as_ref(),
            d_block_table: &self.step_io.d_block_table,
            max_step_tokens: self.step_io.max_step_tokens,
            has_active_mrope: self.step_io.has_active_mrope,
            has_rope_pos_delta: self.has_rope_pos_delta,
            mrope_positions_ptr: self.step_io.mrope_positions_ptr(),
            vision: Some(&self.vision),
            d_embed_local_ids: None,
            hc_peer_pool: &self.hc_peer_pool,
            ple_scratch: self.ple_scratch.as_ref(),
            foreign_engram_scratch: self.foreign_engram_scratch.as_ref(),
            df_aux_taps: self.dflash2.as_ref().map(|d| d.d_aux_taps.as_slice()),
            allow_verify_gdn_3in1: true,
            sp_hc_graph_safe,
            spec_verify_class: false,
        }
    }

    #[inline]
    pub(super) fn max_spec_steps(&self) -> usize {
        self.dflash2
            .as_ref()
            .map(|d| d.shared.steps)
            .or_else(|| self.mtp.as_ref().map(|m| m.shared.steps))
            .unwrap_or(0)
    }

    #[inline]
    pub(super) fn active_capture_k(&self) -> usize {
        // Stage 2 (wide verification): capture/verify widths may exceed the model drafter's
        // own step count up to the fused GDN verify ceiling (suffix-drafted rounds).
        let max_k = self.max_spec_steps().max(SPEC_VERIFY_K_CEIL);
        if max_k == 0 {
            0
        } else {
            self.capture_spec_k.clamp(1, max_k)
        }
    }

    #[inline]
    fn dflash2_ref(&self) -> Result<&DFlash2State> {
        self.dflash2
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Qwen4 DFlash2 state not initialized"))
    }

    #[inline]
    fn dflash2_mut(&mut self) -> Result<&mut DFlash2State> {
        self.dflash2
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("Qwen4 DFlash2 state not initialized"))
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
        let inter_local = (model_cfg.intermediate_size / tp_size).max(1) as i32;
        let moe_inter_local = (model_cfg.moe_intermediate_size / tp_size).max(1) as i32;
        let shared_inter_local = (model_cfg.shared_expert_intermediate_size / tp_size) as i32;
        let num_experts = model_cfg.num_experts.max(1) as i32;
        let top_k = model_cfg.num_experts_per_tok.max(1) as i32;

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

        let use_hc = arena.has("hyper_connection_mixer.hc_norm.weight");
        let mut final_hc = if use_hc {
            Some(resolve_hc_weights(&arena, "hyper_connection_mixer", false)?)
        } else {
            None
        };
        let (hc_count, hc_lowrank, hyper_dim) = if let Some(ref fhc) = final_hc {
            let hdim = fhc.up.out_features();
            let hc = (hdim / hidden_size).max(1);
            let lr = fhc.down.out_features();
            (hc, lr, hdim)
        } else {
            (1, 1, hidden_size)
        };

        let mut embed_lm =
            resolve_embed_and_lm_head(&arena, model_cfg, rank, tp_size, vocab_size, use_hc)?;
        let resolved_layers = resolve_target_layers(&arena, model_cfg, use_hc)?;
        let mut layers = resolved_layers.layers;
        let num_kv_layers = resolved_layers.num_kv_layers;
        let num_gdn_layers = resolved_layers.num_gdn_layers;
        let has_qsa_indexer = resolved_layers.has_qsa_indexer;

        let stream = sess.compute_stream();
        let max_pos = plan.max_context.max(1024);
        let cos_sin_cache = sess.alloc_buffer(max_pos * (rotary_dim as usize) * 4)?;
        ops_attn::rope_init_fp64_cache(
            DeviceMutPtr::from_buf(&cos_sin_cache),
            max_pos as i32,
            rotary_dim,
            model_cfg.rope_theta,
            model_cfg.yarn_factor,
            stream,
        )?;

        let qsa_indexer_heads = resolved_layers.qsa_indexer_heads;
        let qsa_indexer_dim = resolved_layers.qsa_indexer_dim;
        let qsa_indexer_budget = 2048i32;
        let qsa_page_size_idx = (block_size / 4).max(1);
        let qsa_topk_num_pages = (qsa_indexer_budget + block_size - 1) / block_size + 1;

        let max_batch = resolve_max_batch(plan);
        let has_dflash2_weights = crate::blocks::dflash2::has_dflash2_weights(&arena);
        let df_meta_early: Option<Vec<i32>> = if has_dflash2_weights && plan.mtp_steps > 0 {
            let (meta_t, meta_ptr) = arena
                .get_opt("dflash2.config_meta")
                .or_else(|| arena.get_opt("dflash2.meta"))
                .ok_or_else(|| anyhow::anyhow!("missing dflash2 config_meta/meta tensor"))?;
            Some(ops_mem::read_device_vec(
                DevicePtr::from_raw(meta_ptr),
                meta_t.shape[0] as usize,
                stream,
            )?)
        } else {
            None
        };
        let df_steps = if let Some(ref meta) = df_meta_early {
            let df_block = meta.get(6).copied().unwrap_or(8).max(2) as usize;
            let max_df_k = (df_block - 1).min(7);
            plan.mtp_steps.min(max_df_k)
        } else {
            0
        };
        let has_mtp_weights = !has_dflash2_weights && has_standalone_mtp_weights(&arena);
        let mtp_steps = if has_mtp_weights && plan.mtp_steps > 0 {
            plan.mtp_steps.min(5)
        } else {
            0
        };
        let mtp_kv_layers = if mtp_steps > 0 {
            count_mtp_layers(&arena)
        } else {
            0
        };
        let spec_steps = df_steps.max(mtp_steps);
        // Dynamic VRAM-aware speculative batch cap: up to 64 on >=24 GiB GPUs (e.g. 32GB V100),
        // up to 32 on 16 GiB GPUs (fits GDN + KV cleanly without OOM).
        let spec_batch_cap = if plan.vram.total_vram_bytes >= 24 * 1024 * 1024 * 1024 {
            64
        } else {
            32
        };
        let spec_max_batch = if spec_steps > 0 {
            max_batch.clamp(1, spec_batch_cap)
        } else {
            0
        };
        let df_max_batch = if df_steps > 0 { spec_max_batch } else { 0 };
        let lane_extra_gdn_slots = if plan.prefill_lane.enabled {
            plan.prefill_lane.max_concurrent_jobs
        } else {
            0
        };
        let max_step_tokens = plan
            .prefill_chunk
            .max(max_batch)
            .max(spec_max_batch * (spec_steps + 1))
            .max(256);
        let max_blocks_per_seq_cap = plan.max_context.div_ceil(plan.block_size) + 1;
        let graph_max_kv_len = plan.max_context.min(1_048_576) as i32;
        let spec_rbuf_nmax = spec_max_batch.max(1);
        let gdn_replay_eligible = spec_steps > 0
            && verify_replay_dims_eligible(
                num_gdn_layers,
                gdn_k_head_dim,
                gdn_v_head_dim,
                gdn_conv_kernel,
                gdn_v_heads_local,
                spec_rbuf_nmax,
                spec_steps + 1,
            );
        let (usable_gdn_slots, phys_gdn_slots) = buffers::compute_qwen4_gdn_slots(
            max_batch,
            spec_steps,
            spec_max_batch,
            lane_extra_gdn_slots,
            gdn_replay_eligible,
        );
        embed_lm
            .vocab_embed
            .alloc_scratch(sess, max_step_tokens, stream)?;

        let min_prepack_workspace_bytes = detect_moe_prepack_workspace_bytes(
            &layers,
            num_experts as usize,
            hidden_size as usize,
            moe_inter_local as usize,
        );
        let caches = alloc_kv_and_gdn_caches(
            sess,
            &arena,
            plan,
            rank,
            tp_size,
            vocab_size,
            hidden_size,
            top_k,
            block_size,
            local_q_heads,
            local_kv_heads,
            head_dim,
            use_hc,
            num_kv_layers,
            num_gdn_layers,
            has_qsa_indexer,
            qsa_page_size_idx,
            qsa_indexer_dim,
            gdn_k_heads_local,
            gdn_v_heads_local,
            gdn_k_head_dim,
            gdn_v_head_dim,
            gdn_conv_kernel,
            max_step_tokens,
            max_batch,
            usable_gdn_slots,
            phys_gdn_slots,
            spec_steps,
            spec_rbuf_nmax,
            df_meta_early.as_deref(),
            mtp_kv_layers,
            min_prepack_workspace_bytes,
            stream,
        )?;
        let kv_arena = caches.kv_arena;
        let gdn_pool = caches.gdn_pool;
        let dcp = if plan.dcp_size > 1 {
            Some(DcpAttentionState::alloc(
                sess,
                rank,
                tp_size,
                plan.dcp_size,
                max_step_tokens,
                local_q_heads,
                head_dim,
                stream,
            )?)
        } else {
            None
        };

        let (ple_shared, ple_scratch) = match init_ple_state(
            sess,
            &arena,
            layers.len(),
            rank,
            hidden_size,
            hyper_dim,
            max_step_tokens,
            gdn_pool.total_slots,
            stream,
        )? {
            Some((sh, sc)) => (Some(sh), Some(sc)),
            None => (None, None),
        };

        let (foreign_engram_shared, foreign_engram_scratch) = match init_foreign_engram_state(
            sess,
            &arena,
            rank,
            hidden_size,
            hyper_dim,
            max_step_tokens,
            gdn_pool.total_slots,
            stream,
        )? {
            Some((sh, sc)) => (Some(sh), Some(sc)),
            None => (None, None),
        };

        let dflash2 = if let Some(ref meta) = df_meta_early {
            Some(init_dflash2_state(
                sess,
                &arena,
                model_cfg,
                meta,
                rank,
                tp_size,
                block_size,
                plan.kv_codec,
                max_pos,
                kv_arena.total_blocks,
                caches.df_ring,
                max_step_tokens,
                max_batch,
                max_blocks_per_seq_cap,
                kv_arena.dummy_block,
                gdn_pool.dummy_slot,
                gdn_pool.phys_dummy_slot,
                df_steps,
                df_max_batch,
                stream,
            )?)
        } else {
            None
        };
        let mtp = if mtp_steps > 0 {
            Some(init_mtp_state(
                sess,
                &arena,
                model_cfg,
                plan,
                rank,
                tp_size,
                hidden_size,
                hc_count,
                use_hc,
                local_kv_heads,
                head_dim,
                block_size,
                plan.kv_codec,
                kv_arena.total_blocks,
                qsa_page_size_idx,
                qsa_indexer_dim,
                caches.qsa_ring_slot_bytes,
                gdn_pool.total_slots,
                max_step_tokens,
                spec_max_batch,
                mtp_steps,
                stream,
            )?)
        } else {
            None
        };

        let max_logit_rows = max_batch.max(spec_max_batch * (spec_steps + 1)).max(1);
        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens,
                max_batch,
                max_pad_tokens: max_batch,
                max_blocks_per_seq_cap,
                dummy_kv_block: kv_arena.dummy_block,
                dummy_state_slot: gdn_pool.dummy_slot,
                has_slot_mapping: true,
                has_state_slots: true,
                has_token_to_seq: true,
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
                vocab_local: embed_lm.lm_head_vocab_local,
                vocab_offset: embed_lm.lm_head_vocab_offset,
                sharded: embed_lm.lm_head_sharded,
                max_logit_rows,
                max_full_logit_rows: max_batch.max(1),
                max_last_hidden_rows: max_logit_rows,
                alloc_packed_argmax: tp_size == 2 || tp_size == 4,
                alloc_verify_tokens: 0,
                lm_head_policy: plan.accel.lm_head.policy,
                top1_policy: plan.accel.lm_head_top1.policy,
                weight: LmHeadWeight::RawFp16(embed_lm.lm_head),
            },
            stream,
        )?;
        if dflash2.is_some() || mtp.is_some() {
            lm_head.init_qpn8_qpn4_heads(sess, true, stream)?;
        }

        let d_seq_lens_cblocks = sess.alloc_zeroed(max_batch * 4, stream)?;
        let d_gdn_state_slots = sess.alloc_zeroed(max_batch * 4, stream)?;
        let d_rope_positions = sess.alloc_zeroed(max_step_tokens * 4, stream)?;

        let gdn_sigmoid_output_gate = use_hc;
        let moe_decode_slots =
            512usize.max(spec_max_batch * (spec_steps + 1)) * (top_k as usize).max(8);
        let scratch = Qwen4Scratch::alloc(
            sess,
            &Qwen4ScratchConfig {
                hidden_size,
                hc_count,
                hc_lowrank,
                hyper_dim,
                use_hc,
                alloc_residual: !use_hc || mtp.as_ref().is_some_and(|m| !m.shared.use_hc),
                inter_local,
                moe_inter_local,
                shared_inter_local,
                num_experts,
                top_k,
                local_q_heads,
                local_kv_heads,
                head_dim,
                gdn_qkv_dim_local: gdn_pool.qkv_dim_local,
                gdn_v_dim_local: gdn_pool.v_dim_local,
                gdn_v_heads_local: gdn_v_heads_local.max(1),
                has_qsa_indexer,
                qsa_indexer_heads,
                qsa_indexer_dim,
                qsa_topk_num_pages,
                max_tokens: max_step_tokens,
                moe_decode_slots,
                workspace_bytes: caches.workspace_bytes,
            },
            stream,
        )?;

        let qpn8_moe_layers = prepack_moe_qpn8(
            sess,
            &mut layers,
            &scratch.d_workspace,
            model_cfg,
            hidden_size,
            moe_inter_local,
            shared_inter_local,
            num_experts,
            top_k,
            stream,
        )?;
        let _nvfp4_moe_layers = prepack_moe_nvfp4(
            sess,
            &mut layers,
            &scratch.d_workspace,
            model_cfg,
            hidden_size,
            moe_inter_local,
            shared_inter_local,
            num_experts,
            top_k,
            stream,
        )?;
        pack_hc_and_attn_weights(
            sess,
            &mut layers,
            &mut final_hc,
            use_hc,
            tp_size,
            plan.nvlink_full_mesh,
            rank,
            hidden_size,
            hc_count,
            hc_lowrank,
            stream,
        )?;

        let vision = VisionBridge::from_arena(sess, &arena, hidden_size, stream)?;
        ops_mem::stream_sync(stream)?;
        info!(
            rank,
            layers = layers.len(),
            qpn8_moe_layers,
            use_hc,
            hc_count,
            has_ple = ple_shared.is_some(),
            has_qsa_indexer,
            has_dflash2 = dflash2.is_some(),
            has_vision = vision.has_vision(),
            num_experts,
            top_k,
            usable_kv_blocks = kv_arena.usable_blocks,
            phys_kv_blocks = kv_arena.phys_total_blocks,
            dcp_size = plan.dcp_size,
            usable_gdn_slots = gdn_pool.usable_slots,
            phys_gdn_slots = gdn_pool.phys_usable_slots,
            prefix_gdn_slots = gdn_pool.prefix_slots,
            "initialized Qwen4MoeRank"
        );

        let (mrope_section, mrope_interleaved) = resolve_mrope_config(
            &format!("{} {}", model_cfg.architecture, model_cfg.model_type),
            rotary_dim as usize,
            model_cfg.mrope_section,
            model_cfg.mrope_interleaved,
        );
        let mut accel = plan.accel.clone();
        accel.spec_draft_steps = spec_steps;
        if let Some(ref df) = dflash2 {
            accel.spec_draft_steps = df.shared.steps;
            if accel.spec.policy != SpecAccelPolicy::DFlash2Parallel || !accel.spec.active {
                let mode = if plan.spec_dynamic && df.shared.steps > 1 {
                    format!("dynamic K<={}", df.shared.steps)
                } else {
                    format!("fixed K={}", df.shared.steps)
                };
                accel.spec = AccelDecision::active(
                    SpecAccelPolicy::DFlash2Parallel,
                    format!(
                        "DFlash2-{} ({mode}) parallel block draft + {}L target verify",
                        df.shared.steps,
                        layers.len()
                    ),
                );
            }
        } else if let Some(ref m) = mtp {
            accel.spec_draft_steps = m.shared.steps;
            if accel.spec.policy != SpecAccelPolicy::MtpAutoregressive || !accel.spec.active {
                let mode = if plan.spec_dynamic && m.shared.steps > 1 {
                    format!("dynamic K<={}", m.shared.steps)
                } else {
                    format!("fixed K={}", m.shared.steps)
                };
                accel.spec = AccelDecision::active(
                    SpecAccelPolicy::MtpAutoregressive,
                    format!(
                        "native MTP-{} ({mode}) autoregressive draft + {}L target verify",
                        m.shared.steps,
                        layers.len()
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
        accel.lm_head =
            resolve_loaded_lm_head_decision(tp_size, &lm_head, dflash2.as_ref(), mtp.as_ref());

        let phys_dummy_gdn_slot = gdn_pool.phys_dummy_slot;
        let capture_spec_k = dflash2
            .as_ref()
            .map(|d| d.shared.steps)
            .or_else(|| mtp.as_ref().map(|m| m.shared.steps))
            .unwrap_or(0);
        let shared = Arc::new(Qwen4Shared {
            _arena: arena,
            rank,
            tp_size,
            dcp_size: plan.dcp_size,
            hidden_size,
            hc_count,
            hc_lowrank,
            hyper_dim,
            use_hc,
            inter_local,
            moe_inter_local,
            shared_inter_local,
            num_experts,
            top_k,
            norm_topk_prob: model_cfg.norm_topk_prob,
            local_q_heads,
            local_kv_heads,
            head_dim,
            rotary_dim,
            rope_theta: model_cfg.rope_theta as f32,
            mrope_section,
            mrope_interleaved,
            rms_eps: model_cfg.rms_norm_eps,
            gemma_rms_norm: model_cfg.gemma_rms_norm,
            qsa_indexer_heads,
            qsa_indexer_dim,
            qsa_indexer_budget,
            qsa_page_size_idx,
            qsa_topk_num_pages,
            has_qsa_indexer,
            gdn_sigmoid_output_gate,
            qsa_ring_slot_bytes: caches.qsa_ring_slot_bytes,
            graph_max_kv_len,
            max_blocks_per_seq_cap,
            vocab_embed: embed_lm.vocab_embed,
            final_norm: embed_lm.final_norm,
            final_hc,
            layers,
            cos_sin_cache,
            kv_arena,
            gdn_pool,
            k_idx_caches: caches.k_idx_caches,
            qsa_raw_k_rings: caches.qsa_raw_k_rings,
            ple: ple_shared,
            foreign_engram: foreign_engram_shared,
            dflash2: dflash2.as_ref().map(|d| Arc::clone(&d.shared)),
            mtp: mtp.as_ref().map(|m| Arc::clone(&m.shared)),
        });

        Ok(Self {
            shared,
            scratch,
            accel,
            dcp,
            step_io,
            lm_head,
            vision,
            hc_peer_pool: OnceLock::new(),
            ple_scratch,
            foreign_engram_scratch,
            dflash2,
            mtp,
            spec_timer: crate::blocks::SpecGpuTimer::default(),
            capture_spec_k,
            d_seq_lens_cblocks,
            d_gdn_state_slots,
            d_rope_positions,
            h_rope_positions: vec![0; max_step_tokens],
            has_rope_pos_delta: false,
            h_seq_lens_cblocks: vec![0; max_batch],
            h_pad_seq_lens_cb: vec![0; max_batch],
            h_pad_gdn_state_slots: vec![phys_dummy_gdn_slot; max_batch],
        })
    }
}
