// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Qwen4-MoE KV/GDN cache budgeting, QSA aux rings, and slot management (safe Rust).

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatQuantLayout, OnecatStream, Session};
use onecat_plan::{KvCodecKind, SM70ExecutionPlan};
use onecat_weights::WeightArena;
use tracing::info;

use crate::blocks::gdn_pool::compute_dynamic_prefix_gdn_slots_with_kv_floor;
use crate::blocks::{
    DcpAttentionState, GdnPoolConfig, HybridGdnPool, PagedKvArena, verify_replay_dims_eligible,
};

use super::Qwen4MoeRank;
use super::types::{MoeExpertFormat, MoeOrDenseMlp, Qwen4Layer};

/// Computes the exact minimum workspace bytes required for in-place load-time MoE weight
/// prepacking (NVFP4 QPN2 and/or FP8 block-128 QPN8) so `d_workspace` is sized BEFORE KV
/// budgeting and completely decoupled from `prefill_chunk`.
pub(super) fn required_moe_prepack_workspace_bytes(
    num_experts: usize,
    hidden_size: usize,
    moe_inter_local: usize,
    has_nvfp4: bool,
    has_fp8: bool,
) -> usize {
    if num_experts == 0 || hidden_size == 0 || moe_inter_local == 0 {
        return 0;
    }
    let mut need = 0usize;
    if has_nvfp4 && hidden_size.is_multiple_of(32) && moe_inter_local.is_multiple_of(32) {
        let w13_codes = num_experts
            .saturating_mul(2 * moe_inter_local)
            .saturating_mul(hidden_size / 2);
        let w13_scales = num_experts
            .saturating_mul(2 * moe_inter_local)
            .saturating_mul(hidden_size / 16);
        let w2_codes = num_experts
            .saturating_mul(hidden_size)
            .saturating_mul(moe_inter_local / 2);
        let w2_scales = num_experts
            .saturating_mul(hidden_size)
            .saturating_mul(moe_inter_local / 16);
        let nvfp4_need = (w13_codes.next_multiple_of(256).saturating_add(w13_scales))
            .max(w2_codes.next_multiple_of(256).saturating_add(w2_scales));
        need = need.max(nvfp4_need);
    }
    if has_fp8 && hidden_size.is_multiple_of(128) && moe_inter_local.is_multiple_of(32) {
        let w13_bytes = num_experts
            .saturating_mul(2 * moe_inter_local)
            .saturating_mul(hidden_size);
        let w2_bytes = num_experts
            .saturating_mul(hidden_size)
            .saturating_mul(moe_inter_local);
        need = need.max(w13_bytes.max(w2_bytes));
    }
    need
}

/// Inspects resolved target layers to determine the minimum in-place MoE prepack workspace bytes.
pub(super) fn detect_moe_prepack_workspace_bytes(
    layers: &[Qwen4Layer],
    num_experts: usize,
    hidden_size: usize,
    moe_inter_local: usize,
) -> usize {
    let has_nvfp4 = layers.iter().any(|l| {
        matches!(
            &l.mlp,
            MoeOrDenseMlp::Moe(m)
                if matches!(
                    m.format,
                    MoeExpertFormat::Nvfp4 {
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW,
                        ..
                    }
                )
        )
    });
    let has_fp8 = layers.iter().any(|l| {
        matches!(
            &l.mlp,
            MoeOrDenseMlp::Moe(m)
                if matches!(
                    m.format,
                    MoeExpertFormat::Fp8Block {
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32,
                        block_n: 128,
                        block_k: 128,
                        w13_scales,
                        w2_scales,
                        ..
                    } if !w13_scales.is_null() && !w2_scales.is_null()
                )
        )
    });
    required_moe_prepack_workspace_bytes(
        num_experts,
        hidden_size,
        moe_inter_local,
        has_nvfp4,
        has_fp8,
    )
}

/// Maps the main QSA KV codec to the codec used by DFlash2's 5-layer context KV cache.
/// When main QSA KV uses 4-bit `Tq4Nc`, DFlash2 keeps `Int8PerTokenHead` (~180 MB) so draft
/// acceptance stays lossless without duplicating TQ4 kernels in DFlash2.
#[inline]
pub(super) fn effective_df_kv_codec(kv_codec: KvCodecKind) -> KvCodecKind {
    if kv_codec == KvCodecKind::Tq4Nc {
        KvCodecKind::Int8PerTokenHead
    } else {
        kv_codec
    }
}

/// Computes `(total_bytes, scale_byte_offset, scale_bytes)` for one DFlash2 K or V layer buffer.
/// For `Fp8E4m3` / `Int8PerTokenHead`, quantized KV elements occupy `[0..data_bytes)` and
/// 256B-aligned per-token-head FP32 scales occupy `[scale_offset..total_bytes)` inside the buffer.
#[inline]
pub(super) fn df_kv_buffer_layout(
    total_kv_blocks: usize,
    block_size: usize,
    df_local_kv: usize,
    df_head_dim: usize,
    kv_codec: KvCodecKind,
) -> (usize, usize, usize) {
    let data_bytes =
        (total_kv_blocks * block_size * df_local_kv * df_head_dim * kv_codec.bytes_per_elem_x2())
            / 2;
    if kv_codec.has_scales() {
        let scale_offset = data_bytes.next_multiple_of(256);
        let scale_bytes = total_kv_blocks * block_size * df_local_kv * std::mem::size_of::<f32>();
        (scale_offset + scale_bytes, scale_offset, scale_bytes)
    } else {
        (data_bytes, 0, 0)
    }
}

pub(super) struct KvAndGdnCaches {
    pub df_ring: Option<super::dflash2_ring::Layout>,
    pub(super) workspace_bytes: usize,
    pub(super) qsa_ring_slot_bytes: usize,
    pub(super) kv_arena: PagedKvArena,
    pub(super) gdn_pool: HybridGdnPool,
    pub(super) k_idx_caches: Vec<DeviceBuffer>,
    pub(super) qsa_raw_k_rings: Vec<DeviceBuffer>,
}

pub(super) struct Qwen4KvBudgetArgs {
    pub usable_vram_bytes: usize,
    pub total_vram_bytes: usize,
    pub nvlink_full_mesh: bool,
    pub arena_bytes: usize,
    pub tp_size: usize,
    pub dcp_size: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub local_q_heads: usize,
    pub local_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub kv_codec: KvCodecKind,
    pub top_k: usize,
    pub use_hc: bool,
    pub num_kv_layers: usize,
    pub num_gdn_layers: usize,
    pub has_qsa_indexer: bool,
    pub qsa_page_size_idx: usize,
    pub qsa_indexer_dim: usize,
    pub gdn_k_heads_local: usize,
    pub gdn_v_heads_local: usize,
    pub gdn_k_head_dim: usize,
    pub gdn_v_head_dim: usize,
    pub gdn_conv_kernel: usize,
    pub phys_gdn_slots: usize,
    pub enable_prefix_cache: bool,
    pub max_step_tokens: usize,
    pub max_batch: usize,
    pub spec_steps: usize,
    pub spec_rbuf_nmax: usize,
    pub df_kv_per_block: usize,
    pub has_dflash2: bool,
    pub mtp_kv_layers: usize,
    pub min_prepack_workspace_bytes: usize,
    pub prefill_lane_reserve_bytes: usize,
    pub min_kv_tokens_for_ctx: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Qwen4KvBudgetResult {
    pub workspace_bytes: usize,
    pub total_per_block: usize,
    pub gdn_phys_vram_bytes: usize,
    pub prefix_gdn_slots: usize,
    pub prefix_gdn_budget_bytes: usize,
    pub runtime_and_scratch_bytes: usize,
    pub avail_kv_bytes: usize,
    pub total_kv_blocks: usize,
}

/// Computes logical and physical GDN slot counts for `Qwen4MoeRank` so all `max_batch` active
/// sequences plus a full `spec_max_batch * (spec_steps + 1)` speculative verify scratch window
/// always fit without starving `policy.rs::draft_width` when `max_batch > spec_max_batch`
/// (e.g. 16 GiB C64 with `spec_max_batch=32`, RSI-0057). Under 3-in-1 verify replay, physical
/// GPU VRAM remains decoupled at `max_batch + 4 + lane_extra_gdn_slots` (0 extra VRAM).
#[inline]
pub(super) fn compute_qwen4_gdn_slots(
    max_batch: usize,
    spec_steps: usize,
    spec_max_batch: usize,
    lane_extra_gdn_slots: usize,
    replay_eligible: bool,
) -> (usize, usize) {
    let active_base = max_batch + 4 + lane_extra_gdn_slots;
    let usable = if spec_steps > 0 {
        active_base + spec_max_batch * (spec_steps + 1)
    } else {
        active_base
    };
    let phys = if replay_eligible {
        active_base.min(usable)
    } else {
        usable
    };
    (usable, phys)
}

/// Computes exact per-rank Qwen4-MoE / Qwen3.5-MoE KV block capacity from actual arena,
/// decoupled physical GDN pool, dynamic GDN prefix pool, DCP scratch, activation/prepack
/// buffers, and multi-tier runtime graph headroom.
pub(super) fn compute_qwen4_kv_budget(a: &Qwen4KvBudgetArgs) -> Qwen4KvBudgetResult {
    let dcp_div = a.dcp_size.max(1);
    let main_kv_data_per_block =
        (a.block_size * a.local_kv_heads * a.head_dim * a.kv_codec.bytes_per_elem_x2()) / 2;
    let main_kv_scale_per_block = if a.kv_codec.has_scales() {
        a.block_size * a.local_kv_heads * std::mem::size_of::<f32>()
    } else {
        0
    };
    let main_kv_per_block =
        (a.num_kv_layers * 2 * (main_kv_data_per_block + main_kv_scale_per_block)) / dcp_div;
    let idx_per_block = if a.has_qsa_indexer {
        (a.num_kv_layers + a.mtp_kv_layers) * a.qsa_page_size_idx * a.qsa_indexer_dim * 2
    } else {
        0
    };
    let mtp_kv_per_block =
        (a.mtp_kv_layers * 2 * (main_kv_data_per_block + main_kv_scale_per_block)) / dcp_div;
    let total_per_block =
        (main_kv_per_block + idx_per_block + a.df_kv_per_block + mtp_kv_per_block).max(1);

    // Exact base physical GDN pool VRAM (decoupled active + 1 dummy + 3-in-1 replay).
    let gdn_qkv_local =
        2 * a.gdn_k_heads_local * a.gdn_k_head_dim + a.gdn_v_heads_local * a.gdn_v_head_dim;
    let gdn_conv_slot = gdn_qkv_local * a.gdn_conv_kernel.saturating_sub(1) * 2;
    let gdn_ssm_slot = a.gdn_v_heads_local * a.gdn_k_head_dim * a.gdn_v_head_dim * 4;
    let gdn_slot_bytes = a.num_gdn_layers * (gdn_conv_slot + gdn_ssm_slot);
    let replay_eligible = a.spec_steps > 0
        && verify_replay_dims_eligible(
            a.num_gdn_layers,
            a.gdn_k_head_dim as i32,
            a.gdn_v_head_dim as i32,
            a.gdn_conv_kernel as i32,
            a.gdn_v_heads_local as i32,
            a.spec_rbuf_nmax,
            a.spec_steps + 1,
        );
    let replay_bytes = if replay_eligible {
        let rbuf_layer = 2
            * a.spec_rbuf_nmax
            * 8
            * (a.gdn_k_heads_local * 128 + a.gdn_v_heads_local * 128 + a.gdn_v_heads_local * 2)
            * 4;
        let chist_layer = 2 * a.spec_rbuf_nmax * 8 * gdn_qkv_local * 2;
        a.num_gdn_layers * (rbuf_layer + chist_layer)
    } else {
        0
    };
    let base_gdn_phys_bytes = (a.phys_gdn_slots + 1) * gdn_slot_bytes + replay_bytes;

    // Exact workspace (decoupled from prefill_chunk for in-place NVFP4/FP8 MoE prepack),
    // activations, LM head/hot QPN8, DCP scratch, and multi-tier graph node headroom.
    let runtime_ws = ((a.max_step_tokens * a.top_k * a.hidden_size * 2) + 32 * 1024 * 1024)
        .clamp(160 * 1024 * 1024, 320 * 1024 * 1024);
    let workspace_bytes = runtime_ws.max(a.min_prepack_workspace_bytes);
    let q_dim_local = a.local_q_heads * a.head_dim;
    let kv_dim_local = a.local_kv_heads * a.head_dim;
    let qkv_cols = gdn_qkv_local.max(q_dim_local);
    let z_cols = (a.gdn_v_heads_local * a.gdn_v_head_dim).max(q_dim_local);
    let hc_act_mult = if a.use_hc { 16usize } else { 0usize };
    let act_bytes = a.max_step_tokens
        * (a.hidden_size * (5 + hc_act_mult) + qkv_cols + 2 * z_cols + 2 * kv_dim_local + 6144)
        * 2;
    let max_logit_rows = a
        .max_batch
        .max(a.spec_rbuf_nmax * (a.spec_steps + 1))
        .max(1);
    let logits_bytes = max_logit_rows * a.vocab_size * 4;
    let hot_lm_bytes = if a.spec_steps > 0 {
        let local_v = a.vocab_size / a.tp_size.max(1);
        if a.hidden_size == 2560 {
            (local_v * a.hidden_size * 3) / 2
        } else {
            local_v * a.hidden_size * 2
        }
    } else {
        0
    };
    let dcp_scratch_bytes = DcpAttentionState::scratch_vram_bytes(
        a.tp_size,
        dcp_div,
        a.max_step_tokens,
        a.local_q_heads,
        a.head_dim,
    );
    // Load-time prepack delta: router/shared pack + TP4 1-hop HC packed weights (or TP1/2 M8)
    // + optional DFlash2 M8/aux/graphs (~480 MiB) + multi-tier spec graph node headroom (~48 MiB).
    let total_layers = a.num_kv_layers + a.num_gdn_layers;
    let moe_router_pack_bytes = total_layers * 1024 * 1024;
    let use_hc_1hop = a.tp_size == 4 && a.nvlink_full_mesh;
    let skip_optional_hc_m8 =
        !use_hc_1hop && a.total_vram_bytes > 0 && a.total_vram_bytes < 24 * 1024 * 1024 * 1024;
    let hc_m8_pack_bytes = if a.use_hc {
        if use_hc_1hop {
            ((2 * total_layers + 3) * ((a.hidden_size * a.hidden_size) / 2 + 32 * 1024))
                .min(512 * 1024 * 1024)
        } else if skip_optional_hc_m8 {
            // Optional `pack_hc_m8` (~658 MiB) is skipped on <24 GiB PCIe cards (#1930).
            0
        } else {
            let lowrank = if a.hidden_size >= 2560 { 320 } else { 256 };
            ((2 * total_layers + 1) * 8 * a.hidden_size * lowrank)
                .clamp(512 * 1024 * 1024, 768 * 1024 * 1024)
        }
    } else {
        0
    };
    let df_aux_pack_bytes = if a.has_dflash2 { 384 * 1024 * 1024 } else { 0 };
    let spec_multitier_graph_headroom = if a.spec_steps > 1 {
        48 * 1024 * 1024
    } else {
        0
    };
    let runtime_graph_headroom = if a.has_dflash2 {
        if a.max_batch <= 4 {
            288 * 1024 * 1024
        } else {
            384 * 1024 * 1024
        }
    } else {
        256 * 1024 * 1024
    } + spec_multitier_graph_headroom;
    let runtime_and_scratch_bytes = workspace_bytes
        + act_bytes
        + logits_bytes
        + hot_lm_bytes
        + dcp_scratch_bytes
        + moe_router_pack_bytes
        + hc_m8_pack_bytes
        + df_aux_pack_bytes
        + runtime_graph_headroom;

    // Dynamically size GDN prefix snapshot pool from remaining post-base VRAM while preserving
    // >= 75% of free VRAM for KV cache blocks. Subtract Mini-PD prefill-lane reserve first so
    // KV budgeting never over-allocates when Same-GPU Mini-PD is enabled.
    let free_vram_after_base = a
        .usable_vram_bytes
        .saturating_sub(a.arena_bytes.saturating_add(base_gdn_phys_bytes))
        .saturating_sub(runtime_and_scratch_bytes)
        .saturating_sub(a.prefill_lane_reserve_bytes);
    let min_kv_bytes = if a.min_kv_tokens_for_ctx > 0 && a.block_size > 0 {
        a.min_kv_tokens_for_ctx
            .div_ceil(a.block_size)
            .saturating_add(1)
            .saturating_mul(total_per_block)
    } else {
        0
    };
    let (prefix_gdn_slots, prefix_gdn_budget_bytes) =
        compute_dynamic_prefix_gdn_slots_with_kv_floor(
            a.enable_prefix_cache,
            a.num_gdn_layers,
            gdn_conv_slot,
            gdn_ssm_slot,
            free_vram_after_base,
            a.max_batch,
            min_kv_bytes,
        );
    let gdn_phys_vram_bytes = base_gdn_phys_bytes.saturating_add(prefix_gdn_budget_bytes);
    let avail_kv_bytes = free_vram_after_base.saturating_sub(prefix_gdn_budget_bytes);
    let max_indexable_blocks = (i32::MAX as usize) / a.block_size.max(1) - 1;
    let total_kv_blocks = (avail_kv_bytes / total_per_block).min(max_indexable_blocks);
    Qwen4KvBudgetResult {
        workspace_bytes,
        total_per_block,
        gdn_phys_vram_bytes,
        prefix_gdn_slots,
        prefix_gdn_budget_bytes,
        runtime_and_scratch_bytes,
        avail_kv_bytes,
        total_kv_blocks,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn alloc_kv_and_gdn_caches(
    sess: &Session,
    arena: &WeightArena,
    plan: &SM70ExecutionPlan,
    rank: usize,
    tp_size: usize,
    vocab_size: i32,
    hidden_size: i32,
    top_k: i32,
    block_size: i32,
    local_q_heads: i32,
    local_kv_heads: i32,
    head_dim: i32,
    use_hc: bool,
    num_kv_layers: usize,
    num_gdn_layers: usize,
    has_qsa_indexer: bool,
    qsa_page_size_idx: i32,
    qsa_indexer_dim: i32,
    gdn_k_heads_local: i32,
    gdn_v_heads_local: i32,
    gdn_k_head_dim: i32,
    gdn_v_head_dim: i32,
    gdn_conv_kernel: i32,
    max_step_tokens: usize,
    max_batch: usize,
    usable_gdn_slots: usize,
    phys_gdn_slots: usize,
    spec_steps: usize,
    spec_rbuf_nmax: usize,
    df_meta_early: Option<&[i32]>,
    mtp_kv_layers: usize,
    min_prepack_workspace_bytes: usize,
    stream: OnecatStream,
) -> Result<KvAndGdnCaches> {
    if !matches!(
        plan.kv_codec,
        KvCodecKind::Fp16
            | KvCodecKind::Fp8E4m3
            | KvCodecKind::Int8PerTokenHead
            | KvCodecKind::Tq4Nc
    ) {
        bail!(
            "Qwen4Moe KV cache supports fp16, fp8_e4m3, int8_per_token_head, or tq4_nc (got {})",
            plan.kv_codec.as_str()
        );
    }
    if plan.kv_codec == KvCodecKind::Tq4Nc {
        let info = onecat_ops::runtime::query_backend_info()?;
        let caps = onecat_plan::BackendCapabilities::from_backend_info(&info);
        if !caps.contains(onecat_plan::BackendCapabilities::KV_TQ4_QSA_D256) {
            bail!(
                "loaded backend library ({}, abi={}) does not advertise ONECAT_CAP_KV_TQ4_QSA_D256; \
                 rebuild or update lib1cat_sm70.so before using --kv-codec tq4_nc",
                info.backend_lib,
                info.abi_version
            );
        }
    }

    let dcp_size = plan.dcp_size.max(1);
    let dcp_rank = plan.dcp_rank(rank);
    let df_kv_codec = effective_df_kv_codec(plan.kv_codec);
    let df_kv_per_block = if let Some(meta) = df_meta_early {
        let df_num_layers = meta[0] as usize;
        let df_kv_heads_total = meta[4] as usize;
        let df_head_dim = meta[5] as usize;
        let df_local_kv = (df_kv_heads_total / tp_size).max(1);
        let df_data_per_block =
            ((block_size as usize) * df_local_kv * df_head_dim * df_kv_codec.bytes_per_elem_x2())
                / 2;
        let df_scale_per_block = if df_kv_codec.has_scales() {
            (block_size as usize) * df_local_kv * std::mem::size_of::<f32>()
        } else {
            0
        };
        df_num_layers * 2 * (df_data_per_block + df_scale_per_block)
    } else {
        0
    };

    let prefill_lane_reserve_bytes = if plan.prefill_lane.enabled {
        plan.prefill_lane.estimated_vram_reserve_bytes
    } else {
        0
    };
    let live_usable_cap = onecat_ops::runtime::device_query(sess.device_id())
        .ok()
        .map(|info| {
            let free = info.free_vram_bytes as usize;
            let driver_headroom = 192 * 1024 * 1024;
            (arena.manifest.arena_bytes as usize)
                .saturating_add(free.saturating_sub(driver_headroom))
        });
    let effective_usable_vram = match live_usable_cap {
        Some(cap) => (plan.vram.usable_vram_bytes as usize).min(cap),
        None => plan.vram.usable_vram_bytes as usize,
    };
    let mut budget = compute_qwen4_kv_budget(&Qwen4KvBudgetArgs {
        usable_vram_bytes: effective_usable_vram,
        total_vram_bytes: plan.vram.total_vram_bytes as usize,
        nvlink_full_mesh: plan.nvlink_full_mesh,
        arena_bytes: arena.manifest.arena_bytes as usize,
        tp_size,
        dcp_size,
        vocab_size: vocab_size as usize,
        hidden_size: hidden_size as usize,
        local_q_heads: local_q_heads as usize,
        local_kv_heads: local_kv_heads as usize,
        head_dim: head_dim as usize,
        block_size: block_size as usize,
        kv_codec: plan.kv_codec,
        top_k: top_k as usize,
        use_hc,
        num_kv_layers,
        num_gdn_layers,
        has_qsa_indexer,
        qsa_page_size_idx: qsa_page_size_idx as usize,
        qsa_indexer_dim: qsa_indexer_dim as usize,
        gdn_k_heads_local: gdn_k_heads_local as usize,
        gdn_v_heads_local: gdn_v_heads_local as usize,
        gdn_k_head_dim: gdn_k_head_dim as usize,
        gdn_v_head_dim: gdn_v_head_dim as usize,
        gdn_conv_kernel: gdn_conv_kernel as usize,
        phys_gdn_slots,
        enable_prefix_cache: plan.enable_prefix_cache,
        max_step_tokens,
        max_batch,
        spec_steps,
        spec_rbuf_nmax,
        df_kv_per_block,
        has_dflash2: df_meta_early.is_some(),
        mtp_kv_layers,
        min_prepack_workspace_bytes,
        prefill_lane_reserve_bytes,
        min_kv_tokens_for_ctx: plan.max_context,
    });
    // Keep prefix snapshot and lane reservations unchanged. Only the main arena scales
    // with context when a rank owns an independent per-sequence draft window.
    let df_ring = df_meta_early
        .and_then(|m| {
            if plan.prefill_lane.enabled
                || plan.pp_size != 1
                || !has_qsa_indexer
                || num_gdn_layers == 0
            {
                return None;
            }
            super::dflash2_ring::Layout::new(
                *m.get(10)?,
                block_size as usize,
                spec_rbuf_nmax + phys_gdn_slots + 1 + budget.prefix_gdn_slots,
                spec_steps,
            )
        })
        .filter(|r| r.blocks() < budget.total_kv_blocks);
    if let Some(r) = df_ring {
        let table_bytes = spec_rbuf_nmax * (plan.max_context.div_ceil(block_size as usize) + 1) * 4;
        let reserved = r.blocks() * df_kv_per_block + table_bytes + max_step_tokens * 4 + 65536;
        budget.avail_kv_bytes = budget.avail_kv_bytes.saturating_sub(reserved);
        budget.total_per_block -= df_kv_per_block;
        budget.total_kv_blocks = (budget.avail_kv_bytes / budget.total_per_block)
            .min(i32::MAX as usize / block_size as usize - 1);
        if rank == 0 {
            info!(
                window = r.window,
                draft_blocks = r.blocks(),
                reserved,
                "DFlash2 sliding KV ring"
            );
        }
    }
    let workspace_bytes = budget.workspace_bytes;
    let total_kv_blocks = onecat_plan::VramBudget::require_blocks(budget.total_kv_blocks, 64)?;
    if rank == 0 {
        info!(
            kv_codec = plan.kv_codec.as_str(),
            dcp_size,
            total_kv_blocks,
            plan_kv_blocks = plan.vram.num_kv_blocks,
            per_block_kb = budget.total_per_block / 1024,
            avail_kv_mb = budget.avail_kv_bytes / (1024 * 1024),
            gdn_phys_mb = budget.gdn_phys_vram_bytes / (1024 * 1024),
            prefix_gdn_slots = budget.prefix_gdn_slots,
            workspace_mb = workspace_bytes / (1024 * 1024),
            scratch_reserve_mb = budget.runtime_and_scratch_bytes / (1024 * 1024),
            prefill_lane_reserve_mb = prefill_lane_reserve_bytes / (1024 * 1024),
            spec_steps,
            mtp_kv_layers,
            "budgeted Qwen4 KV cache blocks (exact VRAM audit + DCP + decoupled/dynamic GDN)"
        );
    }

    let kv_arena = PagedKvArena::alloc_dcp(
        sess,
        num_kv_layers,
        total_kv_blocks,
        block_size as usize,
        local_kv_heads as usize,
        head_dim as usize,
        plan.kv_codec,
        dcp_size,
        dcp_rank,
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
            prefix_budget_bytes: budget.prefix_gdn_budget_bytes,
        },
        stream,
    )?;
    if spec_steps > 0 {
        gdn_pool.init_verify_replay(sess, rank, spec_rbuf_nmax, spec_steps + 1, false, stream)?;
    }

    let idx_cache_bytes = if has_qsa_indexer {
        total_kv_blocks * (qsa_page_size_idx as usize) * (qsa_indexer_dim as usize) * 2
    } else {
        0
    };
    let qsa_ring_slot_bytes = 4 * (qsa_indexer_dim as usize) * 2;
    let mut k_idx_caches = Vec::with_capacity(num_kv_layers);
    let mut qsa_raw_k_rings = Vec::with_capacity(num_kv_layers);
    if has_qsa_indexer {
        for _ in 0..num_kv_layers {
            k_idx_caches.push(sess.alloc_zeroed(idx_cache_bytes, stream)?);
            qsa_raw_k_rings
                .push(sess.alloc_zeroed(gdn_pool.total_slots * qsa_ring_slot_bytes, stream)?);
        }
    }

    Ok(KvAndGdnCaches {
        df_ring,
        workspace_bytes,
        qsa_ring_slot_bytes,
        kv_arena,
        gdn_pool,
        k_idx_caches,
        qsa_raw_k_rings,
    })
}

impl Qwen4MoeRank {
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
        let (d_rlen, d_rmap) = if let Some(ref mut df) = self.dflash2 {
            let slot_elems = df.meta_slot_elems;
            for (i, &(phys, rlen, rmap)) in pending.iter().enumerate() {
                self.h_pad_gdn_state_slots[i] = phys;
                df.h_ver_meta_slab[9 * slot_elems + i] = rlen;
                df.h_ver_meta_slab[10 * slot_elems + i] = rmap;
            }
            self.d_gdn_state_slots
                .copy_from_host_slice(&self.h_pad_gdn_state_slots[..n], stream)?;
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf_offset(&df.d_ver_meta_slab, 9 * slot_elems * 4),
                &df.h_ver_meta_slab[9 * slot_elems..11 * slot_elems],
                stream,
            )?;
            (df.ver_slot_ptr(9), df.ver_slot_ptr(10))
        } else if let Some(ref mtp) = self.mtp {
            let mut h_rlen = Vec::with_capacity(n);
            let mut h_rmap = Vec::with_capacity(n);
            for (i, &(phys, rlen, rmap)) in pending.iter().enumerate() {
                self.h_pad_gdn_state_slots[i] = phys;
                h_rlen.push(rlen);
                h_rmap.push(rmap);
            }
            self.d_gdn_state_slots
                .copy_from_host_slice(&self.h_pad_gdn_state_slots[..n], stream)?;
            mtp.d_gdn_replay_lens
                .copy_from_host_slice(&h_rlen, stream)?;
            mtp.d_gdn_rmap.copy_from_host_slice(&h_rmap, stream)?;
            (
                DevicePtr::from_buf(&mtp.d_gdn_replay_lens),
                DevicePtr::from_buf(&mtp.d_gdn_rmap),
            )
        } else {
            return Ok(());
        };
        let gdn_rms_eps = if self.shared.gdn_sigmoid_output_gate {
            -self.shared.rms_eps
        } else {
            self.shared.rms_eps
        };
        self.shared.gdn_pool.launch_replay_flush(
            sess,
            DevicePtr::from_buf(&self.d_gdn_state_slots),
            d_rlen,
            d_rmap,
            n as i32,
            gdn_rms_eps,
            stream,
        )
    }

    pub(super) fn zero_recurrent_slots(
        &mut self,
        slots: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        self.shared.zero_recurrent_slots_shared(slots, true, stream)
    }
}

#[cfg(test)]
#[path = "buffers_tests.rs"]
mod tests;
