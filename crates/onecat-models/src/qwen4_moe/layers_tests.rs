// SPDX-License-Identifier: Apache-2.0
// Unit tests for Qwen4-MoE TP4 SP-HC eligibility and layer tap helpers.

use super::super::shared::qwen4_allow_m8_decode_proj;
use super::{tp4_sp_hc_dims_eligible, tp4_sp_hc_min_rows};

#[test]
fn tp4_sp_hc_min_rows_matches_minimum_across_all_ranks() {
    for num_tokens in 0..=512usize {
        let sp_lt = num_tokens.div_ceil(4);
        let min_across_ranks = (0..4usize)
            .map(|rank| num_tokens.saturating_sub(rank * sp_lt).min(sp_lt))
            .min()
            .unwrap_or(0);
        assert_eq!(tp4_sp_hc_min_rows(num_tokens), min_across_ranks);
    }
    // Regression guard for the exact tokens where ranks 0..2 had >=32 while rank 3 had <32.
    for deadlocking_tokens in [129usize, 130, 133] {
        assert!(tp4_sp_hc_min_rows(deadlocking_tokens) < 32);
    }
    assert_eq!(tp4_sp_hc_min_rows(128), 32);
    assert_eq!(tp4_sp_hc_min_rows(131), 32);
    assert_eq!(tp4_sp_hc_min_rows(132), 33);
    assert_eq!(tp4_sp_hc_min_rows(134), 32);
}

#[test]
fn tp4_sp_hc_dims_unlocks_qwen4_mtp4_and_flash_next_48l() {
    let ok = |h: i32, lora: i32, mtp: bool, nt: i32, max_t: usize| {
        let hb = max_t * (h as usize) * 2;
        tp4_sp_hc_dims_eligible(h, 4, lora, 4 * h, mtp, nt, max_t, (hb, 4 * hb, 4 * hb))
    };
    assert!(ok(2048, 256, true, 4096, 4096)); // Qwen4-35B MTP4
    assert!(ok(2560, 320, true, 4096, 4096)); // Flash-Next 48L MTP5
    assert!(!ok(2560, 320, true, 4095, 4095)); // non-mul4 padding overflow
    assert!(!ok(2560, 320, true, 129, 4096)); // rank-3 <32 guard
    assert!(!ok(2560, 320, true, 16384, 16384)); // >16 MiB AG cap
    assert!(!ok(2564, 320, false, 512, 4096)); // H % 8 != 0
    // Insufficient `d_hyper` rejects HC-MTP gather while non-MTP remains allowed.
    let small_h = (4096 * 2560 * 2, 1024 * 10240 * 2, 4096 * 10240 * 2);
    let chk = |m: bool| tp4_sp_hc_dims_eligible(2560, 4, 320, 10240, m, 4096, 4096, small_h);
    assert!(!chk(true) && chk(false));
}

#[test]
fn m8_decode_proj_only_activates_for_decode_and_verify_never_prefill_blocks() {
    for q in [1, 2, 4, 5, 6, 8] {
        assert!(qwen4_allow_m8_decode_proj(true, q));
        assert!(!qwen4_allow_m8_decode_proj(false, q));
    }
    // Cached 16/32-token prefix prefill chunks must stay in FP16 to match M=48/64/4096.
    for q in [9, 16, 32, 48, 64, 4096] {
        assert!(!qwen4_allow_m8_decode_proj(true, q));
        assert!(!qwen4_allow_m8_decode_proj(false, q));
    }
}
