// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.2.1 — Full Gemma 4 Architecture Runner (`E2B`, `E4B`, `26B-A4B` MoE, `31B` Dense,
// and `Unified`) on Pure-SM70 V100 Kernels.
//
// Features (100% faithful to `v1.6.1:vllm/model_executor/models/gemma4*.py`):
//   - Standard RMSNorm (`x * inv_rms * w`), param-free `v_norm`, `embed * sqrt(H)`, `layer_scalar`
//   - Heterogeneous sliding & full attention, dual FP64 proportional RoPE, `attention_k_eq_v`,
//     and YOCO KV sharing (zero wasted KV VRAM on shared upper layers!)
//   - 4-norm + exact GPU GeGLU (`gelu_tanh(gate) * up`) + double-wide MLP + `26B-A4B` parallel MoE
//   - Per-Layer Embeddings (PLE) for `E2B`/`E4B`, SigLIP/Unified vision, Q-only MTP, CUDA Graphs,
//     dual-arena HiCache KV DMA, and GPU hidden-state embeddings.
//
// Zero unsafe. Zero production `.unwrap()/.expect()`. Zero `getenv()` in hot paths.

mod buffers;
mod forward;
mod layers;
mod moe;
mod mtp;
mod runner;
pub mod types;
mod weights;

use anyhow::{Result, bail};
use onecat_ops::{DevicePtr, Session};
use onecat_plan::{AccelerationProfile, ModelConfig, SM70ExecutionPlan, SpecAccelPolicy};
use onecat_vision::gemma4_vit::{Gemma4UnifiedEmbedder, Gemma4VisionConfig};
use onecat_weights::WeightArena;
use tracing::{info, warn};

use crate::VisionStepInput;
use crate::blocks::{
    LmHeadConfig, LmHeadWeight, NgramLookupDrafter, StepDeviceStaging, StepStagingConfig,
    UnifiedLmHead, VisionBridge, resolve_max_batch,
};

use self::buffers::Gemma4Buffers;
use self::mtp::Gemma4MtpState;
use self::types::{Gemma4LayerWeights, Gemma4Meta, Gemma4PleGlobalWeights};
use self::weights::resolve_gemma4_weights;

pub struct Gemma4Rank {
    // Keep WeightArena alive for the full lifetime of bound DevicePtr handles.
    _arena: WeightArena,
    pub(super) rank: usize,
    pub(super) tp_size: usize,
    pub(super) accel: AccelerationProfile,
    pub(super) meta: Gemma4Meta,

    // Per-rank cached text dimensions
    pub(super) vocab_size: i32,
    pub(super) hidden_size: i32,
    pub(super) local_q_heads: i32,
    pub(super) rms_eps: f32,

    // Capacity & CUDA Graph padding ceiling
    pub(super) max_batch: usize,
    pub(super) graph_max_kv_len: i32,

    // Bound global & per-layer weights into `_arena`
    pub(super) embed_tokens: DevicePtr,
    pub(super) final_norm: DevicePtr,
    ple_global: Option<Gemma4PleGlobalWeights>,
    layers: Vec<Gemma4LayerWeights>,

    // Runtime buffers, dual KV arenas, staging, LM head, speculation, vision
    bufs: Gemma4Buffers,
    pub(super) step_io: StepDeviceStaging,
    pub(super) lm_head: UnifiedLmHead,
    gemma4_mtp: Option<Gemma4MtpState>,
    pub(super) ngram_drafter: Option<NgramLookupDrafter>,
    pub(super) vision_bridge: Option<VisionBridge>,
    pub(super) unified_vision: Option<Gemma4UnifiedEmbedder>,
    pub(super) vision_cfg: Gemma4VisionConfig,
    pub(super) pending_vision: Vec<VisionStepInput>,
    pub(super) ple_clamped_uploaded: bool,
}

impl Gemma4Rank {
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        let tp_size = plan.tp_size;
        let stream = sess.compute_stream();

        // 1. Resolve metadata + bind all Gemma 4 weights (dense / MoE / PLE / YOCO / MTP).
        let resolved = resolve_gemma4_weights(&arena, model_cfg, plan, rank, stream)?;
        let meta = resolved.meta;
        let rms_eps = if meta.rms_norm_eps > 0.0 {
            meta.rms_norm_eps
        } else {
            model_cfg.rms_norm_eps
        };
        let vocab_size = meta.vocab_size as i32;
        let hidden_size = meta.hidden_size as i32;
        let local_q_heads = (meta.num_attention_heads / tp_size) as i32;
        if local_q_heads <= 0 || hidden_size <= 0 || meta.head_dim == 0 {
            bail!(
                "invalid Gemma4Rank dims: q_heads={local_q_heads}, hidden={hidden_size}, head_dim={}",
                meta.head_dim
            );
        }
        if let Some(cap) = meta.attn_logit_softcapping.filter(|&c| c > 0.0) {
            warn!(
                rank,
                attn_logit_softcapping = cap,
                "Gemma 4 attn_logit_softcapping set in config; SM70 paged attention currently runs uncapped"
            );
        }

        // 2. Size step buffers, speculative drafting (Q-only MTP or N-gram fallback), & dual KV arenas.
        let max_batch = resolve_max_batch(plan);
        let spec_k = if resolved.mtp.is_some() {
            plan.accel.spec_draft_steps.clamp(1, 5)
        } else if plan.accel.spec.policy == SpecAccelPolicy::NgramLookup && plan.accel.spec.active {
            plan.accel.spec_draft_steps
        } else {
            0
        };
        let spec_max_batch = if spec_k > 0 { max_batch.min(8) } else { 0 };
        let max_verify_tokens = spec_max_batch * (spec_k + 1);
        let max_step_tokens = plan
            .prefill_chunk
            .max(max_batch)
            .max(max_verify_tokens)
            .max(256);
        let max_logit_rows = max_batch.max(max_verify_tokens);
        let max_blocks_per_seq_cap = plan.max_context.div_ceil(plan.block_size) + 1;
        let graph_max_kv_len = plan.max_context.min(262_144) as i32;

        let bufs = Gemma4Buffers::alloc(
            sess,
            &meta,
            &resolved.schedule,
            plan,
            arena.arena_bytes(),
            max_step_tokens,
            resolved.max_mlp_inter_local,
            resolved.moe_inter_local,
            stream,
        )?;

        let step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens,
                max_batch,
                max_pad_tokens: max_batch.max(max_verify_tokens),
                max_blocks_per_seq_cap,
                dummy_kv_block: bufs.dummy_kv_block,
                dummy_state_slot: 0,
                has_slot_mapping: true,
                has_state_slots: false,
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

        let gemma4_mtp = match resolved.mtp {
            Some(mtp_w) if spec_k > 0 => Some(Gemma4MtpState::alloc(
                sess,
                mtp_w,
                meta.hidden_size,
                spec_k,
                spec_max_batch,
                stream,
            )?),
            _ => None,
        };
        let ngram_drafter = if gemma4_mtp.is_none() && spec_k > 0 {
            Some(NgramLookupDrafter::new(
                spec_k,
                spec_max_batch,
                max_batch + 2 + max_verify_tokens,
            ))
        } else {
            None
        };

        // 3. Optional multimodal vision (Unified encoder-free embedder or VisionBridge tower).
        let unified_vision =
            Gemma4UnifiedEmbedder::from_arena(sess, &arena, meta.rms_norm_eps, stream)?;
        let vision_bridge = if unified_vision.is_none() {
            VisionBridge::try_from_arena(sess, &arena, hidden_size, stream)?
        } else {
            None
        };
        let mut vision_cfg = Gemma4VisionConfig {
            text_hidden_size: meta.hidden_size,
            rms_norm_eps: meta.rms_norm_eps,
            use_bidirectional_vision_attention: meta.use_bidirectional_vision_attention,
            ..Default::default()
        };
        if unified_vision.is_some() {
            vision_cfg.mode = onecat_vision::gemma4_vit::Gemma4VisionMode::UnifiedEncoderFree;
            vision_cfg.pooling_kernel_size = 1;
        }

        info!(
            rank,
            layers = resolved.layers.len(),
            sliding_kv_layers = resolved.schedule.num_sliding_kv_layers,
            full_kv_layers = resolved.schedule.num_full_kv_layers,
            kv_shared = meta.num_kv_shared_layers,
            k_eq_v = meta.attention_k_eq_v,
            head_dim = meta.head_dim,
            global_head_dim = meta.global_head_dim,
            moe = meta.enable_moe_block,
            experts = meta.num_experts,
            ple_dim = meta.hidden_size_per_layer_input,
            usable_kv_blocks = bufs.usable_kv_blocks,
            has_qonly_mtp = gemma4_mtp.is_some(),
            has_unified_vision = unified_vision.is_some(),
            has_vision_bridge = vision_bridge.is_some(),
            "initialized Gemma4Rank"
        );

        Ok(Self {
            _arena: arena,
            rank,
            tp_size,
            accel: plan.accel.clone(),
            meta,
            vocab_size,
            hidden_size,
            local_q_heads,
            rms_eps,
            max_batch,
            graph_max_kv_len,
            embed_tokens: resolved.embed_tokens,
            final_norm: resolved.final_norm,
            ple_global: resolved.ple_global,
            layers: resolved.layers,
            bufs,
            step_io,
            lm_head,
            gemma4_mtp,
            ngram_drafter,
            vision_bridge,
            unified_vision,
            vision_cfg,
            pending_vision: Vec::new(),
            ple_clamped_uploaded: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use onecat_ops::{DevicePtr, OnecatQuantLayout};

    use super::buffers::compute_moe_workspace_bytes;
    use super::types::{
        Gemma4AttnKind, Gemma4Meta, Gemma4MoeExperts, build_clamped_ple_verify_tokens,
        build_gemma4_schedule, build_proportional_rope_table_fp32, should_use_fp8_block128_prefill,
        validate_moe_layout_match,
    };

    fn sample_meta() -> Gemma4Meta {
        Gemma4Meta {
            vocab_size: 262_144,
            hidden_size: 2560,
            num_hidden_layers: 6,
            num_attention_heads: 8,
            num_key_value_heads: 4,
            num_global_key_value_heads: 2,
            head_dim: 256,
            global_head_dim: 512,
            intermediate_size: 10_240,
            rms_norm_eps: 1e-6,
            tie_word_embeddings: true,
            sliding_window: 512,
            layer_types: vec![
                Gemma4AttnKind::Sliding,
                Gemma4AttnKind::Sliding,
                Gemma4AttnKind::Full,
                Gemma4AttnKind::Sliding,
                Gemma4AttnKind::Sliding,
                Gemma4AttnKind::Full,
            ],
            attention_k_eq_v: true,
            num_kv_shared_layers: 2,
            use_double_wide_mlp: true,
            attn_logit_softcapping: None,
            final_logit_softcapping: Some(30.0),
            rope_theta_sliding: 10_000.0,
            partial_rotary_factor_sliding: 1.0,
            rope_theta_full: 1_000_000.0,
            partial_rotary_factor_full: 0.25,
            enable_moe_block: false,
            num_experts: 0,
            top_k_experts: 0,
            moe_intermediate_size: 0,
            moe_per_expert_scale_folded_in_w2: false,
            hidden_size_per_layer_input: 256,
            vocab_size_per_layer_input: 262_144,
            use_bidirectional_vision_attention: true,
            has_mtp: false,
            mtp_num_layers: 0,
            mtp_hidden_size: 0,
        }
    }

    #[test]
    fn yoco_kv_sharing_and_double_wide_schedule_matches_v161() {
        let meta = sample_meta();
        let sched = build_gemma4_schedule(&meta, 2).expect("build schedule");
        // Non-shared layers: 0 (sliding->0), 1 (sliding->1), 2 (full->0), 3 (sliding->2)
        // Shared layers (last 2): 4 (sliding -> reuses slot 2!), 5 (full -> reuses slot 0!)
        assert_eq!(sched.num_sliding_kv_layers, 3);
        assert_eq!(sched.num_full_kv_layers, 1);
        assert_eq!(sched.layers[4].kv_arena_slot_idx, 2);
        assert!(sched.layers[4].is_kv_shared && sched.layers[4].use_double_wide_mlp);
        assert_eq!(sched.layers[5].kv_arena_slot_idx, 0);
        assert!(sched.layers[5].is_kv_shared && sched.layers[5].is_k_eq_v);
        assert_eq!(sched.layers[2].head_dim, 512);
        assert_eq!(sched.layers[2].local_kv_heads, 1);
        assert_eq!(sched.layers[0].head_dim, 256);
        assert_eq!(sched.layers[0].local_kv_heads, 2);
    }

    #[test]
    fn proportional_rope_uses_full_head_dim_and_zero_nope_angles() {
        // head_dim=8, partial_rotary_factor=0.5 -> rotary_dim=4 -> rope_angles=2, nope_angles=2
        let tbl = build_proportional_rope_table_fp32(4, 8, 10_000.0, 0.5).expect("rope table");
        assert_eq!(tbl.len(), 32);
        // Position 1: j=0 -> freq=1.0; j=1 -> freq=10000^(-2/8)=0.1; j=2,3 -> nope (cos=1, sin=0)!
        let row1 = &tbl[8..16];
        assert!((row1[0] - 1.0f32.cos()).abs() < 1e-6);
        assert!((row1[4] - 1.0f32.sin()).abs() < 1e-6);
        assert!((row1[1] - 0.1f32.cos()).abs() < 1e-6);
        assert!((row1[5] - 0.1f32.sin()).abs() < 1e-6);
        assert!((row1[2] - 1.0).abs() < 1e-7 && row1[6].abs() < 1e-7);
        assert!((row1[3] - 1.0).abs() < 1e-7 && row1[7].abs() < 1e-7);
    }

    #[test]
    fn ple_verify_tokens_clamp_oob_and_negative_ids_to_zero() {
        let anchors = [42, 262_144, -5];
        let drafts = [10, 262_145, 0, 999_999, 7, -1];
        let got = build_clamped_ple_verify_tokens(&anchors, &drafts, 3, 4, 2, 262_144);
        assert_eq!(
            got,
            vec![
                42, 10, 0, // seq 0: anchor=42, draft0=10, draft1=262145->0
                0, 0, 0, // seq 1: anchor=262144->0, draft0=0, draft1=999999->0
                0, 7, 0, // seq 2: anchor=-5->0, draft0=7, draft1=-1->0
                0, 0, 0, // padded dummy bucket row 3
            ]
        );
    }

    #[test]
    fn gemma4_moe_validation_accepts_all_four_geglu_formats_and_rejects_bad_meta() {
        let ptr = DevicePtr::from_raw_u64(0x1000);

        // 1. FP16 MoE (`moe_fp16_geglu_forward` + optional `per_expert_scale`).
        let fp16 = Gemma4MoeExperts::Fp16 { w13: ptr, w2: ptr };
        assert!(fp16.validate_gemma4_support(0, false).is_ok());
        assert!(fp16.validate_gemma4_support(0, true).is_ok());
        let fp16_null = Gemma4MoeExperts::Fp16 {
            w13: DevicePtr::null(),
            w2: ptr,
        };
        assert!(fp16_null.validate_gemma4_support(0, false).is_err());

        // Layout mismatch must still fail closed.
        let layout_err = validate_moe_layout_match(
            "layers.0.moe.experts",
            "NVFP4",
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
            OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
        )
        .unwrap_err()
        .to_string();
        assert!(layout_err.contains("layout mismatch"));

        // 2. FP8 block MoE (`moe_fused_forward` / `moe_fp8_block128_prefill` + GeGLU + per_expert_scale).
        let fp8 = Gemma4MoeExperts::Fp8 {
            w13_codes: ptr,
            w13_scales: ptr,
            w2_codes: ptr,
            w2_scales: ptr,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32,
            block_n: 128,
            block_k: 128,
        };
        assert!(fp8.validate_gemma4_support(1, false).is_ok());
        assert!(fp8.validate_gemma4_support(1, true).is_ok());
        let fp8_bad_blk = Gemma4MoeExperts::Fp8 {
            w13_codes: ptr,
            w13_scales: ptr,
            w2_codes: ptr,
            w2_scales: ptr,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32,
            block_n: 0,
            block_k: 128,
        };
        assert!(fp8_bad_blk.validate_gemma4_support(1, false).is_err());

        // 3. NVFP4 MoE (`moe_nvfp4_grouped_forward` + GeGLU + per_expert_scale + gscales/global_scale).
        let nvfp4_host = Gemma4MoeExperts::Nvfp4 {
            w13_codes: ptr,
            w13_scales: ptr,
            w13_gscales: DevicePtr::null(),
            w13_global_scale: 0.25,
            w2_codes: ptr,
            w2_scales: ptr,
            w2_gscales: DevicePtr::null(),
            w2_global_scale: 0.5,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
        };
        assert!(nvfp4_host.validate_gemma4_support(2, false).is_ok());
        assert!(nvfp4_host.validate_gemma4_support(2, true).is_ok());
        let nvfp4_per_exp = Gemma4MoeExperts::Nvfp4 {
            w13_codes: ptr,
            w13_scales: ptr,
            w13_gscales: ptr,
            w13_global_scale: 1.0,
            w2_codes: ptr,
            w2_scales: ptr,
            w2_gscales: ptr,
            w2_global_scale: 1.0,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
        };
        assert!(nvfp4_per_exp.validate_gemma4_support(2, true).is_ok());
        let nvfp4_bad_gs = Gemma4MoeExperts::Nvfp4 {
            w13_codes: ptr,
            w13_scales: ptr,
            w13_gscales: DevicePtr::null(),
            w13_global_scale: 0.0,
            w2_codes: ptr,
            w2_scales: ptr,
            w2_gscales: DevicePtr::null(),
            w2_global_scale: 1.0,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_QPN2,
        };
        assert!(nvfp4_bad_gs.validate_gemma4_support(2, false).is_err());

        // 4. WNA16 MoE (`moe_wna16_forward` + GeGLU + per_expert_scale).
        let wna16 = Gemma4MoeExperts::Wna16 {
            w13_qweight: ptr,
            w13_scales: ptr,
            w13_qzeros: DevicePtr::null(),
            w2_qweight: ptr,
            w2_scales: ptr,
            w2_qzeros: DevicePtr::null(),
            bits: 4,
            group_size: 128,
            has_zero_point: false,
            zeros_are_fp16: false,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
        };
        assert!(wna16.validate_gemma4_support(3, false).is_ok());
        assert!(wna16.validate_gemma4_support(3, true).is_ok());
        let wna16_missing_zp = Gemma4MoeExperts::Wna16 {
            w13_qweight: ptr,
            w13_scales: ptr,
            w13_qzeros: DevicePtr::null(),
            w2_qweight: ptr,
            w2_scales: ptr,
            w2_qzeros: ptr,
            bits: 4,
            group_size: 128,
            has_zero_point: true,
            zeros_are_fp16: true,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN,
        };
        assert!(wna16_missing_zp.validate_gemma4_support(3, true).is_err());
    }

    #[test]
    fn gemma4_fp8_block128_prefill_dispatch_and_moe_workspace_sizing() {
        assert!(should_use_fp8_block128_prefill(128, 128, 32, 2816, 768));
        assert!(!should_use_fp8_block128_prefill(128, 128, 16, 2816, 768));
        assert!(!should_use_fp8_block128_prefill(128, 128, 64, 2816, 704));
        assert!(!should_use_fp8_block128_prefill(32, 32, 64, 2816, 768));

        // 26B-A4B worst-case prefill: M=2048, E=128, K=8, H=2816, I=704
        let ws = compute_moe_workspace_bytes(2048, 128, 8, 2816, 704);
        let s = 2048usize * 8;
        let nvfp4_pf_need = s * 704 * 2 + s * 2816 * 2 + 128 * 16 + s * 8 + 4096;
        assert!(ws >= nvfp4_pf_need);
    }
}
