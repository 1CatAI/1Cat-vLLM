// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for Qwen4-MoE KV/GDN budgeting and Mini-PD VRAM reservation.

use onecat_plan::KvCodecKind;

use super::{Qwen4KvBudgetArgs, compute_qwen4_kv_budget, required_moe_prepack_workspace_bytes};

#[test]
fn exact_qwen4_budget_credits_dcp_and_decoupled_gdn_directly_into_kv_blocks() {
    let gib = 1024 * 1024 * 1024usize;
    let base = Qwen4KvBudgetArgs {
        usable_vram_bytes: (32 * gib * 9) / 10,
        total_vram_bytes: 32 * gib,
        nvlink_full_mesh: true,
        arena_bytes: 10_500 * 1024 * 1024,
        tp_size: 4,
        dcp_size: 1,
        vocab_size: 248_320,
        hidden_size: 2048,
        local_q_heads: 4,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        kv_codec: KvCodecKind::Fp16,
        top_k: 8,
        use_hc: false,
        num_kv_layers: 10,
        num_gdn_layers: 30,
        has_qsa_indexer: false,
        qsa_page_size_idx: 4,
        qsa_indexer_dim: 128,
        gdn_k_heads_local: 4,
        gdn_v_heads_local: 8,
        gdn_k_head_dim: 128,
        gdn_v_head_dim: 128,
        gdn_conv_kernel: 4,
        phys_gdn_slots: 100,
        enable_prefix_cache: true,
        max_step_tokens: 4096,
        max_batch: 16,
        spec_steps: 4,
        spec_rbuf_nmax: 16,
        df_kv_per_block: 0,
        has_dflash2: false,
        mtp_kv_layers: 1,
        min_prepack_workspace_bytes: 0,
        prefill_lane_reserve_bytes: 0,
        min_kv_tokens_for_ctx: 0,
    };
    let legacy = compute_qwen4_kv_budget(&base);
    let mut decoupled_dcp = base;
    decoupled_dcp.phys_gdn_slots = 20;
    decoupled_dcp.dcp_size = 2;
    let after = compute_qwen4_kv_budget(&decoupled_dcp);

    // Decoupled GDN reclaims 80 * 15.53 MiB = 1.24 GiB physical VRAM.
    assert!(legacy.gdn_phys_vram_bytes - after.gdn_phys_vram_bytes > 1200 * 1024 * 1024);
    // Dynamic GDN prefix pool gives >= 64 slots on spacious 32GB V100 without starving KV!
    assert!(after.prefix_gdn_slots >= 64);
    // DCP=2 halves per-block KV bytes (176 KiB -> 88 KiB) and >2x total virtual KV blocks!
    assert_eq!(after.total_per_block * 2, legacy.total_per_block);
    assert!(after.total_kv_blocks > legacy.total_kv_blocks * 2);
}

#[test]
fn flash_next_nvfp4_prepack_workspace_and_dynamic_gdn_prefix_decoupled_from_prefill_chunk() {
    let gib = 1024 * 1024 * 1024usize;
    let mib = 1024 * 1024usize;
    // Flash-Next NVFP4 TP4: 512 experts, H=2560, local_inter=160 -> exact 225 MiB in-place workspace.
    let need_ws = required_moe_prepack_workspace_bytes(512, 2560, 160, true, false);
    assert_eq!(need_ws, 225 * mib);

    for prefill_chunk in [512usize, 1024, 4096] {
        let args = Qwen4KvBudgetArgs {
            usable_vram_bytes: (32 * gib * 9) / 10,
            total_vram_bytes: 32 * gib,
            nvlink_full_mesh: true,
            arena_bytes: 13_500 * mib,
            tp_size: 4,
            dcp_size: 2,
            vocab_size: 248_320,
            hidden_size: 2560,
            local_q_heads: 4,
            local_kv_heads: 1,
            head_dim: 256,
            block_size: 16,
            kv_codec: KvCodecKind::Fp16,
            top_k: 10,
            use_hc: true,
            num_kv_layers: 12,
            num_gdn_layers: 36,
            has_qsa_indexer: true,
            qsa_page_size_idx: 4,
            qsa_indexer_dim: 128,
            gdn_k_heads_local: 4,
            gdn_v_heads_local: 8,
            gdn_k_head_dim: 128,
            gdn_v_head_dim: 128,
            gdn_conv_kernel: 4,
            phys_gdn_slots: 36,
            enable_prefix_cache: true,
            max_step_tokens: prefill_chunk,
            max_batch: 32,
            spec_steps: 4,
            spec_rbuf_nmax: 32,
            df_kv_per_block: 0,
            has_dflash2: false,
            mtp_kv_layers: 1,
            min_prepack_workspace_bytes: need_ws,
            prefill_lane_reserve_bytes: 0,
            min_kv_tokens_for_ctx: 0,
        };
        let res = compute_qwen4_kv_budget(&args);
        assert!(
            res.workspace_bytes >= 225 * mib,
            "prefill_chunk={prefill_chunk} budgeted only {} MiB workspace",
            res.workspace_bytes / mib
        );
        assert!(
            res.total_kv_blocks >= 16_384,
            "prefill_chunk={prefill_chunk} left too few KV blocks ({})",
            res.total_kv_blocks
        );
        assert!(
            res.prefix_gdn_slots >= 64,
            "prefill_chunk={prefill_chunk} got only {} GDN prefix slots",
            res.prefix_gdn_slots
        );
        let free_before_prefix = res.avail_kv_bytes + res.prefix_gdn_budget_bytes;
        assert!(res.avail_kv_bytes >= (free_before_prefix * 3) / 4);
    }

    // Tight 16GB GPU gracefully scales down GDN prefix slots without starving KV blocks.
    let tight = compute_qwen4_kv_budget(&Qwen4KvBudgetArgs {
        usable_vram_bytes: (16 * gib * 9) / 10,
        total_vram_bytes: 16 * gib,
        nvlink_full_mesh: true,
        arena_bytes: 10_500 * mib,
        tp_size: 4,
        dcp_size: 2,
        vocab_size: 248_320,
        hidden_size: 2048,
        local_q_heads: 4,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        kv_codec: KvCodecKind::Fp16,
        top_k: 8,
        use_hc: false,
        num_kv_layers: 10,
        num_gdn_layers: 30,
        has_qsa_indexer: false,
        qsa_page_size_idx: 4,
        qsa_indexer_dim: 128,
        gdn_k_heads_local: 4,
        gdn_v_heads_local: 8,
        gdn_k_head_dim: 128,
        gdn_v_head_dim: 128,
        gdn_conv_kernel: 4,
        phys_gdn_slots: 20,
        enable_prefix_cache: true,
        max_step_tokens: 512,
        max_batch: 16,
        spec_steps: 4,
        spec_rbuf_nmax: 16,
        df_kv_per_block: 0,
        has_dflash2: false,
        mtp_kv_layers: 1,
        min_prepack_workspace_bytes: 128 * mib,
        prefill_lane_reserve_bytes: 0,
        min_kv_tokens_for_ctx: 0,
    });
    let tight_free = tight.avail_kv_bytes + tight.prefix_gdn_budget_bytes;
    assert!(tight.avail_kv_bytes >= (tight_free * 3) / 4);
    assert!(tight.total_kv_blocks >= 4096);
}

#[test]
fn qwen4_prefill_lane_vram_reserve_reduces_kv_blocks_without_underflow() {
    let gib = 1024 * 1024 * 1024usize;
    let mib = 1024 * 1024usize;
    let disabled_args = Qwen4KvBudgetArgs {
        usable_vram_bytes: (32 * gib * 9) / 10,
        total_vram_bytes: 32 * gib,
        nvlink_full_mesh: true,
        arena_bytes: 10_500 * mib,
        tp_size: 4,
        dcp_size: 2,
        vocab_size: 248_320,
        hidden_size: 2048,
        local_q_heads: 4,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        kv_codec: KvCodecKind::Fp16,
        top_k: 8,
        use_hc: true,
        num_kv_layers: 10,
        num_gdn_layers: 30,
        has_qsa_indexer: true,
        qsa_page_size_idx: 4,
        qsa_indexer_dim: 128,
        gdn_k_heads_local: 4,
        gdn_v_heads_local: 8,
        gdn_k_head_dim: 128,
        gdn_v_head_dim: 128,
        gdn_conv_kernel: 4,
        phys_gdn_slots: 20,
        enable_prefix_cache: false,
        max_step_tokens: 2048,
        max_batch: 16,
        spec_steps: 7,
        spec_rbuf_nmax: 16,
        df_kv_per_block: 40 * 1024,
        has_dflash2: true,
        mtp_kv_layers: 0,
        min_prepack_workspace_bytes: 0,
        prefill_lane_reserve_bytes: 0,
        min_kv_tokens_for_ctx: 0,
    };
    let disabled = compute_qwen4_kv_budget(&disabled_args);

    let reserve = 384 * mib;
    let enabled_args = Qwen4KvBudgetArgs {
        phys_gdn_slots: 24,
        prefill_lane_reserve_bytes: reserve,
        ..disabled_args
    };
    let enabled = compute_qwen4_kv_budget(&enabled_args);
    assert!(enabled.avail_kv_bytes < disabled.avail_kv_bytes);
    assert!(enabled.total_kv_blocks < disabled.total_kv_blocks);
    // Exact reservation accounting: disabled - enabled == reserve + 4 extra physical GDN slots.
    let extra_gdn = enabled.gdn_phys_vram_bytes - disabled.gdn_phys_vram_bytes;
    assert_eq!(
        disabled.avail_kv_bytes - enabled.avail_kv_bytes,
        reserve + extra_gdn
    );

    // Oversized reserve saturates cleanly to 0 blocks (zero underflow panic).
    let starved = compute_qwen4_kv_budget(&Qwen4KvBudgetArgs {
        prefill_lane_reserve_bytes: 64 * gib,
        ..disabled_args
    });
    assert_eq!(starved.avail_kv_bytes, 0);
    assert_eq!(starved.total_kv_blocks, 0);
}

#[test]
fn rsi_0057_qwen4_c64_16gb_logical_gdn_slots_never_starve_spec_verify() {
    // 16 GiB C64 with df_max_batch=32, k=7, lane=4:
    // 64 active sequences + 32*(7+1)=256 verify scratch + 8 headroom = 328 logical slots,
    // leaving 328 - 64 = 264 >= 256 free logical slots while keeping phys_slots = 72 (0 extra VRAM).
    let (usable, phys) = super::compute_qwen4_gdn_slots(64, 7, 32, 4, true);
    assert_eq!(usable, 328);
    assert_eq!(phys, 72);
    assert!(usable - 64 >= 32 * 8);

    // 32 GiB C64 with df_max_batch=64, k=7, lane=4: 64 + 64*8 + 8 = 584 logical, 72 physical.
    let (u32, p32) = super::compute_qwen4_gdn_slots(64, 7, 64, 4, true);
    assert_eq!(u32, 584);
    assert_eq!(p32, 72);
    assert!(u32 - 64 >= 64 * 8);

    // Spec disabled: usable == phys == max_batch + 4 + lane.
    let (u0, p0) = super::compute_qwen4_gdn_slots(64, 0, 0, 4, false);
    assert_eq!(u0, 72);
    assert_eq!(p0, 72);
}

#[test]
fn flash_next_df7_32gb_c4_int8_fits_4x128k_and_c1_fp16_fits_262k() {
    let mib = 1024 * 1024usize;
    // Exact Flash-Next NVFP4 + DFlash2 rank0 geometry (31.73 GiB V100, 90% usable = 29,243 MiB).
    let base = Qwen4KvBudgetArgs {
        usable_vram_bytes: 29_243 * mib,
        total_vram_bytes: 32 * 1024 * mib,
        nvlink_full_mesh: true,
        arena_bytes: 21_782 * mib,
        tp_size: 4,
        dcp_size: 2,
        vocab_size: 248_320,
        hidden_size: 2560,
        local_q_heads: 6,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        kv_codec: KvCodecKind::Int8PerTokenHead,
        top_k: 10,
        use_hc: true,
        num_kv_layers: 12,
        num_gdn_layers: 36,
        has_qsa_indexer: true,
        qsa_page_size_idx: 4,
        qsa_indexer_dim: 128,
        gdn_k_heads_local: 4,
        gdn_v_heads_local: 12,
        gdn_k_head_dim: 128,
        gdn_v_head_dim: 128,
        gdn_conv_kernel: 4,
        phys_gdn_slots: 12,
        enable_prefix_cache: true,
        max_step_tokens: 4096,
        max_batch: 4,
        spec_steps: 7,
        spec_rbuf_nmax: 4,
        df_kv_per_block: 5 * 2 * (16 * 2 * 128 + 16 * 2 * 4),
        has_dflash2: true,
        mtp_kv_layers: 0,
        min_prepack_workspace_bytes: 225 * mib,
        prefill_lane_reserve_bytes: 1270 * mib,
        min_kv_tokens_for_ctx: 139_264,
    };
    let c4_int8 = compute_qwen4_kv_budget(&base);
    let c4_tokens = c4_int8.total_kv_blocks.saturating_sub(1) * 16;
    assert!(
        c4_tokens >= 4 * 131_072,
        "Flash-Next DF7 C4 INT8 must fit 4x128K (>=524288 tokens), got {c4_tokens}"
    );
    assert!(c4_int8.prefix_gdn_slots >= 8);

    // C1/C2 FP16 (max_context = 262,144) must fit full 262K without truncation.
    let c2_fp16 = compute_qwen4_kv_budget(&Qwen4KvBudgetArgs {
        kv_codec: KvCodecKind::Fp16,
        max_batch: 2,
        spec_rbuf_nmax: 2,
        phys_gdn_slots: 10,
        df_kv_per_block: 5 * 2 * (16 * 2 * 128 * 2),
        min_kv_tokens_for_ctx: 262_144,
        ..base
    });
    let c2_tokens = c2_fp16.total_kv_blocks.saturating_sub(1) * 16;
    assert!(
        c2_tokens >= 262_144,
        "Flash-Next DF7 C2 FP16 must fit 262K max_context, got {c2_tokens}"
    );
    assert!(c2_fp16.prefix_gdn_slots >= 8);
}

#[test]
fn issue_1930_tp4_16gb_pcie_skips_hc_m8_and_budgets_kv_cleanly() {
    let gib = 1024 * 1024 * 1024usize;
    let mib = 1024 * 1024usize;
    // 4x V100-16GB PCIe (`nvlink_full_mesh = false`) running Qwen4-35B-A3B NVFP4 (~7.14 GiB arena).
    let pcie16 = compute_qwen4_kv_budget(&Qwen4KvBudgetArgs {
        usable_vram_bytes: (16 * gib * 9) / 10,
        total_vram_bytes: 16 * gib,
        nvlink_full_mesh: false,
        arena_bytes: 7311 * mib,
        tp_size: 4,
        dcp_size: 2,
        vocab_size: 248_320,
        hidden_size: 2048,
        local_q_heads: 4,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        kv_codec: KvCodecKind::Fp8E4m3,
        top_k: 8,
        use_hc: true,
        num_kv_layers: 10,
        num_gdn_layers: 30,
        has_qsa_indexer: true,
        qsa_page_size_idx: 4,
        qsa_indexer_dim: 128,
        gdn_k_heads_local: 4,
        gdn_v_heads_local: 8,
        gdn_k_head_dim: 128,
        gdn_v_head_dim: 128,
        gdn_conv_kernel: 4,
        phys_gdn_slots: 12,
        enable_prefix_cache: true,
        max_step_tokens: 2048,
        max_batch: 8,
        spec_steps: 4,
        spec_rbuf_nmax: 8,
        df_kv_per_block: 0,
        has_dflash2: false,
        mtp_kv_layers: 1,
        min_prepack_workspace_bytes: 64 * mib,
        prefill_lane_reserve_bytes: 0,
        min_kv_tokens_for_ctx: 32_768,
    });
    assert!(
        pcie16.total_kv_blocks >= 4096,
        "4x16GB PCIe Qwen4-35B NVFP4 must retain ample KV blocks, got {}",
        pcie16.total_kv_blocks
    );
    // Skipping optional 658 MiB HC M8 on <24 GiB PCIe leaves strictly more KV than 32 GiB PCIe's
    // HC M8 charge at the same usable_vram_bytes.
    let pcie32_charge = compute_qwen4_kv_budget(&Qwen4KvBudgetArgs {
        usable_vram_bytes: (16 * gib * 9) / 10,
        total_vram_bytes: 32 * gib,
        nvlink_full_mesh: false,
        arena_bytes: 7311 * mib,
        tp_size: 4,
        dcp_size: 2,
        vocab_size: 248_320,
        hidden_size: 2048,
        local_q_heads: 4,
        local_kv_heads: 1,
        head_dim: 256,
        block_size: 16,
        kv_codec: KvCodecKind::Fp8E4m3,
        top_k: 8,
        use_hc: true,
        num_kv_layers: 10,
        num_gdn_layers: 30,
        has_qsa_indexer: true,
        qsa_page_size_idx: 4,
        qsa_indexer_dim: 128,
        gdn_k_heads_local: 4,
        gdn_v_heads_local: 8,
        gdn_k_head_dim: 128,
        gdn_v_head_dim: 128,
        gdn_conv_kernel: 4,
        phys_gdn_slots: 12,
        enable_prefix_cache: true,
        max_step_tokens: 2048,
        max_batch: 8,
        spec_steps: 4,
        spec_rbuf_nmax: 8,
        df_kv_per_block: 0,
        has_dflash2: false,
        mtp_kv_layers: 1,
        min_prepack_workspace_bytes: 64 * mib,
        prefill_lane_reserve_bytes: 0,
        min_kv_tokens_for_ctx: 32_768,
    });
    assert!(
        pcie16.runtime_and_scratch_bytes + 512 * mib <= pcie32_charge.runtime_and_scratch_bytes
    );
}
