// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for Qwen3.5 / Qwen3.8 Dense KV/GDN budgeting and Mini-PD reservation.

use super::{
    compute_qwen35_gdn_and_prefix_budget, compute_qwen35_kv_blocks_budget,
    compute_qwen35_spec_gdn_sizing,
};

#[test]
fn c16_mtp4_and_dflash2_7_gdn_sizing_decouples_physical_slots() {
    // C=16 MTP-4: 100 logical scheduler slots, only 20 physical GPU slots under verify replay!
    let (mtp_b, log_slots, phys_slots) = compute_qwen35_spec_gdn_sizing(16, true, 4, true, 0);
    assert_eq!(mtp_b, 16);
    assert_eq!(log_slots, 100);
    assert_eq!(phys_slots, 20);

    // C=16 DFlash2-7: 148 logical scheduler slots, only 20 physical GPU slots!
    let (df_b, df_log_slots, df_phys_slots) = compute_qwen35_spec_gdn_sizing(16, true, 7, true, 0);
    assert_eq!(df_b, 16);
    assert_eq!(df_log_slots, 148);
    assert_eq!(df_phys_slots, 20);

    // Non-replay fallback keeps physical == logical.
    let (_, fb_log, fb_phys) = compute_qwen35_spec_gdn_sizing(16, true, 7, false, 0);
    assert_eq!(fb_log, 148);
    assert_eq!(fb_phys, 148);

    // Serving max_batch=64 with mtp_max_batch=16, k=4:
    // 64 active + 16*(4+1)=80 verify scratch + 4 headroom = 148 logical slots (never starves
    // speculative verify when all 64 slots are busy), while physical stays 68 (0 extra VRAM).
    let (srv_b, srv_log, srv_phys) = compute_qwen35_spec_gdn_sizing(64, true, 4, true, 0);
    assert_eq!(srv_b, 16);
    assert_eq!(srv_log, 148);
    assert!(srv_log - 64 >= 16 * 5);
    assert_eq!(srv_phys, 68);

    // Spec disabled: only active batch + 4 headroom.
    let (no_b, no_log, no_phys) = compute_qwen35_spec_gdn_sizing(64, false, 0, false, 0);
    assert_eq!(no_b, 0);
    assert_eq!(no_log, 68);
    assert_eq!(no_phys, 68);

    // Mini-PD enabled (max_concurrent_jobs = 4): adds +4 to BOTH logical and physical GDN slots!
    let (_, lane_log, lane_phys) = compute_qwen35_spec_gdn_sizing(16, true, 7, true, 4);
    assert_eq!(lane_log, 152);
    assert_eq!(lane_phys, 24);
    let (_, lane_nospec_log, lane_nospec_phys) =
        compute_qwen35_spec_gdn_sizing(16, false, 0, false, 4);
    assert_eq!(lane_nospec_log, 24);
    assert_eq!(lane_nospec_phys, 24);
}

#[test]
fn extra_gdn_vram_reclaims_gigabytes_and_scales_dynamic_prefix_slots() {
    let gib = 1024 * 1024 * 1024u64;
    // Qwen3.8-27B TP4: 48 GDN layers, 4 k-heads, 12 v-heads, d=128, qkv=2560, conv=4.
    let plan_phys_bytes = 48u64 * 20 * (2560 * 3 * 2 + 12 * 128 * 128 * 4);
    let plan_kv_bytes = 17 * gib;
    let (extra_decoupled, pfx_slots_dec, pfx_bytes_dec) = compute_qwen35_gdn_and_prefix_budget(
        48,
        4,
        12,
        128,
        128,
        4,
        20,
        16,
        16,
        true,
        plan_kv_bytes,
        plan_phys_bytes,
        1024 * 1024 * 1024,
    );
    let (extra_coupled, _, pfx_bytes_cpl) = compute_qwen35_gdn_and_prefix_budget(
        48,
        4,
        12,
        128,
        128,
        4,
        148,
        16,
        16,
        true,
        plan_kv_bytes,
        plan_phys_bytes,
        1024 * 1024 * 1024,
    );
    // Decoupled physical sizing (20 slots) saves > 4.5 GiB base GDN vs coupled (148 slots)!
    let base_saved = (extra_coupled - pfx_bytes_cpl) - (extra_decoupled - pfx_bytes_dec);
    assert!(base_saved > 4 * 1024 * 1024 * 1024);
    // 27B TP4 on 4x32GB V100 gets >= 64 dynamic GDN prefix snapshot slots and keeps >= 75% KV!
    assert!(pfx_slots_dec >= 64);
    assert!(plan_kv_bytes as usize - extra_decoupled >= (plan_kv_bytes as usize * 3) / 4);

    // Tight 16GB GPU (27B TP2, 1.5 GiB KV available) gracefully scales down without starving KV.
    let (extra_tight, pfx_tight, pfx_tight_bytes) = compute_qwen35_gdn_and_prefix_budget(
        48,
        8,
        24,
        128,
        128,
        4,
        20,
        4,
        16,
        true,
        1536 * 1024 * 1024,
        plan_phys_bytes * 2,
        0,
    );
    assert!(pfx_tight <= 8);
    assert!(pfx_tight_bytes <= (1536 * 1024 * 1024) / 4);
    assert!(extra_tight < 1024 * 1024 * 1024);
}

#[test]
fn qwen35_prefill_lane_vram_reserve_reduces_kv_blocks_cleanly_without_underflow() {
    let mib = 1024 * 1024usize;
    let gib = 1024 * mib;
    let main_per_block = 16 * 2 * 16 * 256 * 2; // 256 KiB (1 KV head)
    let mtp_per_block = 17 * 2 * 16 * 256 * 2; // 272 KiB (1 KV head)
    let df_per_block = 5 * 2 * 16 * 2 * 128 * 2; // 80 KiB
    let reserve = 384 * mib;

    // 1. DFlash2 enabled: reserve = 0 matches baseline; reserve = 384 MiB subtracts exact blocks.
    let df_off = compute_qwen35_kv_blocks_budget(
        16 * gib,
        65_536,
        main_per_block,
        mtp_per_block,
        df_per_block,
        true,
        256 * mib,
        48 * mib,
        0,
        512 * mib,
        0,
    );
    let df_on = compute_qwen35_kv_blocks_budget(
        16 * gib,
        65_536,
        main_per_block,
        mtp_per_block,
        df_per_block,
        true,
        256 * mib,
        48 * mib,
        0,
        512 * mib,
        reserve,
    );
    assert!(df_on < df_off);
    assert_eq!(df_off - df_on, reserve / (main_per_block + df_per_block));

    // 2. Non-DFlash2 (standalone MTP or standard): reserve = 0 preserves plan_num_kv_blocks;
    //    reserve = 384 MiB trims exact blocks without underflow.
    let no_df_off = compute_qwen35_kv_blocks_budget(
        16 * gib,
        65_536,
        main_per_block,
        mtp_per_block,
        0,
        false,
        0,
        0,
        0,
        0,
        0,
    );
    assert_eq!(no_df_off, 65_536);
    let no_df_on = compute_qwen35_kv_blocks_budget(
        16 * gib,
        65_536,
        main_per_block,
        mtp_per_block,
        0,
        false,
        0,
        0,
        0,
        0,
        reserve,
    );
    assert_eq!(no_df_on, 65_536 - reserve.div_ceil(mtp_per_block));

    // 3. Oversized reserve saturates cleanly to 0 in both branches (zero underflow).
    assert_eq!(
        compute_qwen35_kv_blocks_budget(
            gib,
            4096,
            main_per_block,
            mtp_per_block,
            df_per_block,
            true,
            0,
            0,
            0,
            0,
            64 * gib,
        ),
        0
    );
    assert_eq!(
        compute_qwen35_kv_blocks_budget(
            gib,
            4096,
            main_per_block,
            mtp_per_block,
            0,
            false,
            0,
            0,
            0,
            0,
            64 * gib,
        ),
        0
    );
}
