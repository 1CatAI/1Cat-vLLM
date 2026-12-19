// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Exact pre-load Qwen4-MoE / Flash-Next VRAM budget mirror of
// `onecat_models::qwen4_moe::buffers::compute_qwen4_kv_budget` (pure Rust, zero FFI).

use onecat_ops::DeviceInfo;

use crate::SPEC_VERIFY_K_CEIL;
use crate::accel::{OnecwPackProbe, SpecAccelPolicy};
use crate::capacity::VramBudget;
use crate::config::{EngineConfig, KvCodecKind};
use crate::lane::PrefillLanePlan;
use crate::model_config::{ModelConfig, QuantScheme};

use super::vram_budget::{
    CandidateEval, GIB, MIB, TIGHT_POST_BASE_BYTES, bytes_per_linear_param,
    compute_dynamic_prefix_gdn_slots_plan, estimate_dcp_scratch_bytes, gdn_slot_bytes_per_rank,
    target_min_kv_bytes,
};

/// Exact pre-load mirror of `onecat_models::qwen4_moe::buffers::compute_qwen4_kv_budget` +
/// `PrefillLanePlan::resolve_for_plan`, using exact `rank0.1cw` `arena_bytes` when available.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_qwen4_single(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    first_gpu: &DeviceInfo,
    nvlink_full_mesh: bool,
    spec_budget: (SpecAccelPolicy, usize),
    dcp_size: usize,
    prefill_chunk: usize,
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    pack_probe: Option<OnecwPackProbe>,
) -> CandidateEval {
    let (spec_policy, mtp_steps) = spec_budget;
    let requested_bytes = ((total_vram_bytes as f64) * f64::from(config.gpu_memory_util)) as u64;
    let usable_vram_bytes = requested_bytes.min(free_vram_bytes);

    let has_dflash2 = spec_policy == SpecAccelPolicy::DFlash2Parallel && mtp_steps > 0;
    let use_hc = pack_probe.map_or(
        model_cfg.num_experts >= 512 || model_cfg.has_qsa_layers(),
        |p| p.use_hc,
    );
    let has_qsa_indexer = pack_probe.map_or(model_cfg.has_qsa_layers(), |p| p.has_qsa_indexer);
    let mtp_kv_layers = if mtp_steps == 0 || has_dflash2 {
        0
    } else if let Some(p) = pack_probe
        && p.mtp_kv_layers > 0
    {
        p.mtp_kv_layers
    } else {
        model_cfg.mtp_num_hidden_layers.max(1)
    };

    let estimated_weights_bytes = match pack_probe.filter(|p| p.arena_bytes > 0) {
        Some(p) => p.arena_bytes,
        None => estimate_qwen4_weights_bytes(config, model_cfg, has_dflash2, mtp_kv_layers, use_hc),
    };

    let tp = config.tp_size.max(1);
    let max_batch = config.max_concurrency.max(1);
    let spec_batch_cap = if total_vram_bytes >= 24 * GIB { 64 } else { 32 };
    let spec_max_batch = if mtp_steps > 0 {
        max_batch.clamp(1, spec_batch_cap)
    } else {
        0
    };
    let spec_rbuf_nmax = spec_max_batch.max(1);
    // Stage 2 (wide verification): the 16-token verify ceiling only applies when the wide
    // suffix tier can actually run — CUDA Graphs on, Track B dynamic-K, and a DFlash2-style
    // spec engine (the only family that accepts host-proposed drafts). Otherwise step capacity
    // and the coupled GDN slot pool reserve exactly the model drafter's own width. (The
    // 3-in-1 replay buffers below are the exception: the kernel's rollback-buffer stride is a
    // fixed `kGdnVerifyTMax` layout constant, so they are always sized for the ceiling.)
    let wide_verify = config.enable_cudagraph && config.spec_dynamic && has_dflash2;
    let verify_width = if wide_verify {
        mtp_steps.max(SPEC_VERIFY_K_CEIL) + 1
    } else {
        mtp_steps + 1
    };
    let max_step_tokens = prefill_chunk
        .max(max_batch)
        .max(spec_max_batch * verify_width)
        .max(256);

    let gdn_k_local = model_cfg.linear_num_key_heads / tp;
    let gdn_v_local = model_cfg.linear_num_value_heads / tp;
    let gdn_qkv_local = 2 * gdn_k_local * model_cfg.linear_key_head_dim
        + gdn_v_local * model_cfg.linear_value_head_dim;
    let num_gdn_layers = model_cfg.num_gdn_layers();
    let num_kv_layers = model_cfg.num_kv_layers().div_ceil(config.pp_size.max(1));
    let gdn_slot_bytes = gdn_slot_bytes_per_rank(model_cfg, tp);

    let replay_eligible = mtp_steps > 0
        && num_gdn_layers > 0
        && model_cfg.linear_key_head_dim == 128
        && model_cfg.linear_value_head_dim == 128
        && model_cfg.linear_conv_kernel_dim == 4
        && mtp_steps < SPEC_VERIFY_K_CEIL + 1
        && spec_rbuf_nmax * gdn_v_local <= 4096;
    let replay_bytes: u64 = if replay_eligible {
        let rbuf_layer = 2
            * spec_rbuf_nmax
            * (SPEC_VERIFY_K_CEIL + 1)
            * (gdn_k_local * 128 + gdn_v_local * 128 + gdn_v_local * 2)
            * 4;
        let chist_layer = 2 * spec_rbuf_nmax * (SPEC_VERIFY_K_CEIL + 1) * gdn_qkv_local * 2;
        (num_gdn_layers as u64).saturating_mul((rbuf_layer + chist_layer) as u64)
    } else {
        0
    };
    let phys_gdn_no_lane = if replay_eligible || mtp_steps == 0 {
        max_batch + 4
    } else {
        max_batch + 4 + spec_max_batch * verify_width
    };
    let base_gdn_no_lane =
        ((phys_gdn_no_lane + 1) as u64).saturating_mul(gdn_slot_bytes) + replay_bytes;

    let runtime_and_scratch_bytes = estimate_qwen4_scratch_bytes(
        config,
        model_cfg,
        dcp_size,
        max_step_tokens,
        max_batch,
        mtp_steps,
        spec_rbuf_nmax,
        use_hc,
        has_dflash2,
        num_kv_layers,
        num_gdn_layers,
        pack_probe,
    );

    let free_before_lane = usable_vram_bytes
        .saturating_sub(estimated_weights_bytes.saturating_add(base_gdn_no_lane))
        .saturating_sub(runtime_and_scratch_bytes);
    let mut lane_cfg = config.clone();
    lane_cfg.prefill_chunk = prefill_chunk;
    let prefill_lane = PrefillLanePlan::resolve_for_plan(
        &lane_cfg,
        first_gpu,
        model_cfg,
        nvlink_full_mesh,
        free_before_lane,
    );
    let lane_extra_gdn_slots = if prefill_lane.enabled {
        prefill_lane.max_concurrent_jobs
    } else {
        0
    };
    let lane_reserve_bytes = if prefill_lane.enabled {
        prefill_lane.estimated_vram_reserve_bytes as u64
    } else {
        0
    };
    let lane_extra_gdn_bytes = (lane_extra_gdn_slots as u64).saturating_mul(gdn_slot_bytes);
    let base_gdn_bytes = base_gdn_no_lane.saturating_add(lane_extra_gdn_bytes);
    let free_after_base =
        free_before_lane.saturating_sub(lane_reserve_bytes.saturating_add(lane_extra_gdn_bytes));

    let (mut kv_block_bytes, df_kv_bytes) = compute_qwen4_kv_block_bytes(
        config,
        model_cfg,
        dcp_size,
        num_kv_layers,
        has_qsa_indexer,
        has_dflash2,
        pack_probe.and_then(|p| p.df_kv_geom),
        mtp_kv_layers,
    );
    let min_kv_bytes = target_min_kv_bytes(config, model_cfg, kv_block_bytes, free_after_base);
    let (prefix_gdn_slots, prefix_gdn_budget_bytes) = compute_dynamic_prefix_gdn_slots_plan(
        config.enable_prefix_cache,
        num_gdn_layers,
        gdn_slot_bytes,
        free_after_base,
        max_batch,
        min_kv_bytes,
    );
    // On tight post-base VRAM (< 6 GiB, e.g. Flash-Next 32GB or 35B 16GB), charge the exact
    // dynamic prefix budget so `plan` matches post-load `buffers.rs` within ~1%. On spacious
    // hosts (>= 6 GiB, e.g. 35B 32GB), keep the 16-slot baseline charge in `gdn_state_bytes`.
    let charged_prefix_bytes = if free_after_base < TIGHT_POST_BASE_BYTES {
        prefix_gdn_budget_bytes
    } else {
        (prefix_gdn_slots.min(16) as u64).saturating_mul(gdn_slot_bytes)
    };
    let gdn_state_bytes = base_gdn_bytes.saturating_add(charged_prefix_bytes);
    let mut activation_workspace_bytes =
        runtime_and_scratch_bytes.saturating_add(lane_reserve_bytes);
    let mut avail_kv_bytes = free_after_base.saturating_sub(charged_prefix_bytes);
    let mut exact_avail_kv = free_after_base.saturating_sub(prefix_gdn_budget_bytes);
    let mut num_kv_blocks = avail_kv_bytes.checked_div(kv_block_bytes).unwrap_or(0) as usize;
    let mut exact_blocks = exact_avail_kv.checked_div(kv_block_bytes).unwrap_or(0) as usize;

    // Mirror `qwen4_moe::buffers::alloc_kv_and_gdn_caches` DFlash2 2048 sliding KV ring decoupling
    // when Mini-PD is inactive, PP==1, QSA+GDN are present, and `meta[10]` carries a positive window.
    let phys_gdn_slots = phys_gdn_no_lane + lane_extra_gdn_slots;
    if has_dflash2
        && df_kv_bytes > 0
        && !prefill_lane.enabled
        && config.pp_size == 1
        && has_qsa_indexer
        && num_gdn_layers > 0
        && config.block_size > 0
        && mtp_steps < config.block_size
        && let Some(df_win) = pack_probe.and_then(|p| p.df_sliding_window)
        && df_win > 0
    {
        let pages =
            (df_win as usize + mtp_steps + config.block_size - 1).div_ceil(config.block_size);
        let slots = spec_rbuf_nmax + phys_gdn_slots + 1 + prefix_gdn_slots;
        if let Some(ring_blocks) = pages
            .checked_mul(slots)
            .and_then(|b| b.checked_add(1))
            .filter(|&b| b < exact_blocks)
        {
            let ctx_for_tbl = if config.max_context > 0 {
                config.max_context
            } else if model_cfg.max_position_embeddings > 0 {
                model_cfg.max_position_embeddings
            } else {
                32_768
            };
            let table_bytes = (spec_rbuf_nmax
                .saturating_mul(ctx_for_tbl.div_ceil(config.block_size) + 1)
                .saturating_mul(4)) as u64;
            let ring_reserved = (ring_blocks as u64)
                .saturating_mul(df_kv_bytes)
                .saturating_add(table_bytes)
                .saturating_add((max_step_tokens as u64) * 4)
                .saturating_add(65_536);
            kv_block_bytes = kv_block_bytes.saturating_sub(df_kv_bytes).max(1);
            activation_workspace_bytes = activation_workspace_bytes.saturating_add(ring_reserved);
            avail_kv_bytes = avail_kv_bytes.saturating_sub(ring_reserved);
            exact_avail_kv = exact_avail_kv.saturating_sub(ring_reserved);
            let max_blocks_cap = (i32::MAX as usize / config.block_size).saturating_sub(1);
            num_kv_blocks = (avail_kv_bytes.checked_div(kv_block_bytes).unwrap_or(0) as usize)
                .min(max_blocks_cap);
            exact_blocks = (exact_avail_kv.checked_div(kv_block_bytes).unwrap_or(0) as usize)
                .min(max_blocks_cap);
        }
    }
    let kv_capacity_tokens = num_kv_blocks
        .saturating_sub(1)
        .saturating_mul(config.block_size);
    let effective_kv_tokens = exact_blocks
        .saturating_sub(1)
        .saturating_mul(config.block_size);

    let vram = VramBudget {
        total_vram_bytes,
        usable_vram_bytes,
        estimated_weights_bytes,
        activation_workspace_bytes,
        gdn_state_bytes,
        kv_cache_bytes: (num_kv_blocks as u64).saturating_mul(kv_block_bytes),
        kv_block_bytes,
        num_kv_blocks,
        kv_capacity_tokens,
    };
    CandidateEval {
        max_concurrency: config.max_concurrency,
        prefill_chunk,
        vram,
        prefill_lane,
        effective_kv_tokens,
        prefix_gdn_slots,
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_qwen4_kv_block_bytes(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    dcp_size: usize,
    local_full_layers: usize,
    has_qsa_indexer: bool,
    has_dflash2: bool,
    df_kv_geom: Option<(usize, usize, usize)>,
    mtp_kv_layers: usize,
) -> (u64, u64) {
    let qsa_layers = (local_full_layers as u64).max(1);
    let local_kv_heads = (model_cfg.num_key_value_heads / config.tp_size.max(1)).max(1) as u64;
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
    let main_bytes = (qsa_layers * 2 * (data_per_kv + scale_per_kv)) / dcp_div;
    let qsa_idx_bytes = if has_qsa_indexer {
        qsa_layers * (block_size / 4).max(1) * 256
    } else {
        0
    };
    let (spec_kv_bytes, df_kv_bytes) = if has_dflash2 {
        // Mirror `qwen4_moe::buffers::effective_df_kv_codec`: DFlash2 retains INT8 under TQ4-NC.
        let df_codec = if config.kv_codec == KvCodecKind::Tq4Nc {
            KvCodecKind::Int8PerTokenHead
        } else {
            config.kv_codec
        };
        let (df_layers, df_kv_total, df_hd) =
            df_kv_geom.unwrap_or((5, model_cfg.num_key_value_heads, 128));
        let df_local_kv = (df_kv_total / config.tp_size.max(1)).max(1) as u64;
        let df_data =
            (block_size * df_local_kv * (df_hd as u64) * df_codec.bytes_per_elem_x2() as u64) / 2;
        let df_scale = if df_codec.has_scales() {
            block_size * df_local_kv * 4
        } else {
            0
        };
        let df_b = (df_layers as u64) * 2 * (df_data + df_scale);
        (df_b, df_b)
    } else if mtp_kv_layers > 0 {
        (
            ((mtp_kv_layers as u64) * 2 * (data_per_kv + scale_per_kv)) / dcp_div,
            0,
        )
    } else {
        (0, 0)
    };
    (
        (main_bytes + qsa_idx_bytes + spec_kv_bytes).max(1),
        df_kv_bytes,
    )
}

fn estimate_qwen4_weights_bytes(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    has_dflash2: bool,
    mtp_kv_layers: usize,
    use_hc: bool,
) -> u64 {
    let tp = config.tp_size.max(1) as f64;
    let pp = config.pp_size.max(1) as f64;
    let h = model_cfg.hidden_size as f64;
    let vocab_bytes = (model_cfg.vocab_size as f64) * h * 2.0;
    let lm_head_bytes = if model_cfg.tie_word_embeddings {
        0.0
    } else if config.tp_size > 1 && model_cfg.vocab_size.is_multiple_of(config.tp_size) {
        vocab_bytes / tp
    } else {
        vocab_bytes
    };
    let embed_and_lm = if config.pp_size > 1 {
        vocab_bytes.max(lm_head_bytes)
    } else {
        vocab_bytes + lm_head_bytes
    };

    let expert_bpe = bytes_per_linear_param(model_cfg);
    // On Qwen4/Flash-Next NVFP4/MXFP4 packs, only routed MoE experts are 4-bit; dense GDN,
    // QSA attention, shared expert, and HC mixers remain FP16.
    let dense_bpe = match model_cfg.quant_scheme {
        QuantScheme::Nvfp4 | QuantScheme::Mxfp4 => 2.0,
        _ => expert_bpe,
    };

    let n_gdn = model_cfg.num_gdn_layers() as f64;
    let n_full = model_cfg.num_full_attention_layers() as f64;
    let n_mtp = mtp_kv_layers as f64;
    let target_layers = model_cfg.num_hidden_layers as f64;
    let total_layers = target_layers + n_mtp;
    let gdn_params = h
        * ((model_cfg.gdn_qkv_dim()
            + model_cfg.gdn_v_dim()
            + 2 * model_cfg.linear_num_value_heads
            + model_cfg.gdn_v_dim()) as f64);
    let q_mult = if model_cfg.attn_output_gate { 2.0 } else { 1.0 };
    let full_q_dim = (model_cfg.num_attention_heads * model_cfg.head_dim) as f64;
    let full_kv_dim = (model_cfg.num_key_value_heads * model_cfg.head_dim) as f64;
    let full_params = h * (q_mult * full_q_dim + 2.0 * full_kv_dim + full_q_dim);
    let shared_params = 3.0 * h * (model_cfg.shared_expert_intermediate_size as f64);
    let routed_params =
        (model_cfg.num_experts as f64) * 3.0 * h * (model_cfg.moe_intermediate_size as f64);

    let dense_bytes = ((n_gdn * gdn_params + n_full * full_params + target_layers * shared_params)
        / (tp * pp))
        * dense_bpe;
    let routed_bytes = ((target_layers * routed_params) / (tp * pp)) * expert_bpe;
    let mtp_bytes = if n_mtp > 0.0 {
        let mtp_fc_params = 2.0 * h * h;
        ((mtp_fc_params + n_mtp * (full_params + shared_params + routed_params)) / tp) * 2.0
    } else {
        0.0
    };
    let hc_and_idx_bytes = if use_hc {
        let lowrank = if model_cfg.hidden_size >= 2560 {
            320.0
        } else {
            256.0
        };
        let hc_bytes = (2.0 * total_layers + 1.0) * 8.0 * h * lowrank * 2.0;
        let idx_bytes = (n_full + n_mtp) * h * 640.0 * 2.0;
        hc_bytes + idx_bytes
    } else {
        0.0
    };
    let vision_bytes = if model_cfg.num_experts >= 512
        && model_cfg.architecture.contains("ConditionalGeneration")
    {
        856.0 * (MIB as f64)
    } else {
        0.0
    };
    let dflash2_bytes = if has_dflash2 {
        let df_layers = 5.0 * (full_params + 3.0 * h * (model_cfg.intermediate_size as f64));
        (df_layers / tp) * 2.0 + 192.0 * (MIB as f64)
    } else {
        0.0
    };
    ((embed_and_lm
        + dense_bytes
        + routed_bytes
        + mtp_bytes
        + hc_and_idx_bytes
        + vision_bytes
        + dflash2_bytes)
        * 1.03)
        .ceil() as u64
}

#[allow(clippy::too_many_arguments)]
fn estimate_qwen4_scratch_bytes(
    config: &EngineConfig,
    model_cfg: &ModelConfig,
    dcp_size: usize,
    max_step_tokens: usize,
    max_batch: usize,
    spec_steps: usize,
    spec_rbuf_nmax: usize,
    use_hc: bool,
    has_dflash2: bool,
    num_kv_layers: usize,
    num_gdn_layers: usize,
    pack_probe: Option<OnecwPackProbe>,
) -> u64 {
    let tp = config.tp_size.max(1);
    let h = model_cfg.hidden_size;
    let top_k = model_cfg.num_experts_per_tok.max(1);
    let moe_inter_local = (model_cfg.moe_intermediate_size / tp).max(1);
    let runtime_ws = ((max_step_tokens * top_k * h * 2) + 32 * (MIB as usize))
        .clamp(160 * (MIB as usize), 320 * (MIB as usize));
    let prepack_ws = estimate_moe_prepack_ws(model_cfg, moe_inter_local, pack_probe);
    let workspace_bytes = runtime_ws.max(prepack_ws) as u64;

    let local_q = (model_cfg.num_attention_heads / tp).max(1);
    let local_kv = (model_cfg.num_key_value_heads / tp).max(1);
    let q_dim_local = local_q * model_cfg.head_dim;
    let kv_dim_local = local_kv * model_cfg.head_dim;
    let gdn_qkv_local = model_cfg.gdn_qkv_dim() / tp;
    let gdn_v_local = model_cfg.gdn_v_dim() / tp;
    let qkv_cols = gdn_qkv_local.max(q_dim_local);
    let z_cols = gdn_v_local.max(q_dim_local);
    let hc_act_mult = if use_hc { 16usize } else { 0usize };
    let act_bytes = (max_step_tokens as u64)
        * ((h * (5 + hc_act_mult) + qkv_cols + 2 * z_cols + 2 * kv_dim_local + 6144) as u64)
        * 2;
    let max_logit_rows = max_batch.max(spec_rbuf_nmax * (spec_steps + 1)).max(1);
    let logits_bytes = (max_logit_rows as u64) * (model_cfg.vocab_size as u64) * 4;
    let hot_lm_bytes = if spec_steps > 0 {
        let local_v = (model_cfg.vocab_size / tp) as u64;
        if h == 2560 {
            (local_v * (h as u64) * 3) / 2
        } else {
            local_v * (h as u64) * 2
        }
    } else {
        0
    };
    let dcp_scratch_bytes =
        estimate_dcp_scratch_bytes(tp, dcp_size, max_step_tokens, local_q, model_cfg.head_dim);
    let total_layers = (num_kv_layers + num_gdn_layers) as u64;
    let moe_router_pack_bytes = total_layers * MIB;
    let hc_m8_pack_bytes = if use_hc {
        if tp == 4 {
            ((2 * total_layers + 3) * (((h * h) as u64) / 2 + 32 * 1024)).min(512 * MIB)
        } else {
            512 * MIB
        }
    } else {
        0
    };
    let df_aux_pack_bytes = if has_dflash2 { 384 * MIB } else { 0 };
    let spec_multitier_graph_headroom = if spec_steps > 1 { 48 * MIB } else { 0 };
    let runtime_graph_headroom = if has_dflash2 {
        if max_batch <= 4 { 288 * MIB } else { 384 * MIB }
    } else {
        256 * MIB
    } + spec_multitier_graph_headroom;

    workspace_bytes
        + act_bytes
        + logits_bytes
        + hot_lm_bytes
        + dcp_scratch_bytes
        + moe_router_pack_bytes
        + hc_m8_pack_bytes
        + df_aux_pack_bytes
        + runtime_graph_headroom
}

fn estimate_moe_prepack_ws(
    model_cfg: &ModelConfig,
    moe_inter_local: usize,
    pack_probe: Option<OnecwPackProbe>,
) -> usize {
    let (has_nvfp4, has_fp8) = match pack_probe {
        Some(p) => (p.has_raw_nvfp4_moe, p.has_fp8_block_moe),
        None => (
            model_cfg.quant_scheme == QuantScheme::Nvfp4,
            model_cfg.quant_scheme == QuantScheme::Fp8Block,
        ),
    };
    let e = model_cfg.num_experts;
    let h = model_cfg.hidden_size;
    if e == 0 || h == 0 || moe_inter_local == 0 {
        return 0;
    }
    let mut need = 0usize;
    if has_nvfp4 && h.is_multiple_of(32) && moe_inter_local.is_multiple_of(32) {
        let w13 = (e * 2 * moe_inter_local * (h / 2))
            .next_multiple_of(256)
            .saturating_add(e * 2 * moe_inter_local * (h / 16));
        let w2 = (e * h * (moe_inter_local / 2))
            .next_multiple_of(256)
            .saturating_add(e * h * (moe_inter_local / 16));
        need = need.max(w13.max(w2));
    }
    if has_fp8 && h.is_multiple_of(128) && moe_inter_local.is_multiple_of(32) {
        let w13 = e * 2 * moe_inter_local * h;
        let w2 = e * h * moe_inter_local;
        need = need.max(w13.max(w2));
    }
    need
}
