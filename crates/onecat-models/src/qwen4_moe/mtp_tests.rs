// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pure-Rust unit tests for standalone Qwen4 / Flash-Next MTP prefill skip,
// chunked QSA sparse gating, incremental block_table diff, and GPU round metadata ABI layout.

use super::super::mtp_forward::{
    MtpPrefillFinishedSeq, collect_mtp_prefill_finished, mtp_should_run_qsa_sparse,
    mtp_use_1layer_prefill_fast_path, needs_block_table_compaction,
};
use super::{compute_bt_row_diff, draft_step_kv_slot_index, mtp_round_meta_offsets};

#[test]
fn test_1layer_prefill_fast_path_gate() {
    assert!(!mtp_use_1layer_prefill_fast_path(0));
    assert!(mtp_use_1layer_prefill_fast_path(1));
    assert!(!mtp_use_1layer_prefill_fast_path(2));
    assert!(!mtp_use_1layer_prefill_fast_path(5));
}

#[test]
fn test_collect_mtp_prefill_finished_handles_skip_logits_and_mixed_batches() {
    // Intermediate chunk with skip_logits=true leaves logit_token_indices empty and produces_output=false.
    let empty = collect_mtp_prefill_finished(2, &[false, false], &[0, 1], &[], 64, 4096);
    assert!(empty.is_empty());
    assert!(!needs_block_table_compaction(&empty));

    // Single 128K final chunk (1 output token out of 4096): no compaction needed.
    let single = collect_mtp_prefill_finished(1, &[true], &[7], &[4095], 64, 4096);
    assert_eq!(
        single,
        vec![MtpPrefillFinishedSeq {
            seq_idx: 0,
            mtp_slot: 7,
            src_tok: 4095,
        }]
    );
    assert!(!needs_block_table_compaction(&single));

    // Mixed chunk: seq 0 non-final, seq 1 final, seq 2 invalid slot, seq 3 final, seq 4 OOB tok.
    let mixed = collect_mtp_prefill_finished(
        5,
        &[false, true, true, true, true],
        &[0, 5, -1, 12, 3],
        &[10, 127, 200, 511, 512],
        64,
        512,
    );
    assert_eq!(
        mixed,
        vec![
            MtpPrefillFinishedSeq {
                seq_idx: 1,
                mtp_slot: 5,
                src_tok: 127,
            },
            MtpPrefillFinishedSeq {
                seq_idx: 3,
                mtp_slot: 12,
                src_tok: 511,
            },
        ]
    );
    assert!(needs_block_table_compaction(&mixed));

    // Contiguous prefix [0, 1] needs no compaction.
    let prefix = collect_mtp_prefill_finished(
        3,
        &[true, true, false],
        &[2, 9, 4],
        &[63, 127, 255],
        64,
        256,
    );
    assert_eq!(prefix.len(), 2);
    assert!(!needs_block_table_compaction(&prefix));
}

#[test]
fn test_mtp_qsa_sparse_never_falls_back_to_dense_at_128k() {
    // Even at 128K (131072 tokens > 2048 budget), chunked/TP-sharded scoring keeps sparse enabled.
    assert!(mtp_should_run_qsa_sparse(true, true, 131_072, 2048));
    assert!(mtp_should_run_qsa_sparse(true, true, 2049, 2048));
    assert!(!mtp_should_run_qsa_sparse(true, true, 2048, 2048));
    assert!(!mtp_should_run_qsa_sparse(false, true, 131_072, 2048));
    assert!(!mtp_should_run_qsa_sparse(true, false, 131_072, 2048));
}

#[test]
fn test_incremental_block_table_row_diff() {
    let row = [10, 20, 30, 40];
    // Cold cache uploads full active prefix.
    assert_eq!(compute_bt_row_diff(&[], 0, &row), (0, 4));
    // Identical row uploads 0 bytes (empty range).
    assert_eq!(compute_bt_row_diff(&row, 4, &row), (4, 4));
    // Appending 1 newly allocated KV page uploads only the 1 new entry (4 bytes).
    let grown = [10, 20, 30, 40, 55];
    assert_eq!(compute_bt_row_diff(&row, 4, &grown), (4, 5));
    // Sequence replaced with shorter row uploads full new row.
    let shrunk = [7, 8];
    assert_eq!(compute_bt_row_diff(&row, 4, &shrunk), (0, 2));
    // Single interior change at equal length uploads only [idx, idx+1).
    let mutated = [10, 20, 99, 40];
    assert_eq!(compute_bt_row_diff(&row, 4, &mutated), (2, 3));
    // Interior change plus growth uploads from first changed index through new end.
    let mutated_grown = [10, 99, 30, 40, 55];
    assert_eq!(compute_bt_row_diff(&row, 4, &mutated_grown), (1, 5));
}

#[test]
fn test_draft_step_kv_slot_index_matches_position_base_plus_step_minus_one() {
    // For K=4 (k1=5), draft step s in 1..4 writes token at pos = base + (s - 1),
    // which maps to verify_slot_mapping[seq * k1 + (s - 1)].
    let k1 = 5;
    assert_eq!(draft_step_kv_slot_index(0, k1, 1), 0);
    assert_eq!(draft_step_kv_slot_index(0, k1, 2), 1);
    assert_eq!(draft_step_kv_slot_index(0, k1, 3), 2);
    assert_eq!(draft_step_kv_slot_index(2, k1, 1), 10);
    assert_eq!(draft_step_kv_slot_index(2, k1, 3), 12);
}

#[test]
fn test_mtp_round_meta_offsets_match_cuda_abi() {
    for &(eff_b, k) in &[(1usize, 1usize), (1, 4), (4, 5), (16, 5), (64, 5)] {
        let k1 = k + 1;
        let verify_toks = eff_b * k1;
        let off = mtp_round_meta_offsets(eff_b, k);
        assert_eq!(off.verify_toks, verify_toks);
        assert_eq!(off.v_tok, 0);
        assert_eq!(off.v_pos, verify_toks);
        assert_eq!(off.v_slot, 2 * verify_toks);
        assert_eq!(off.v_out_ss, 3 * verify_toks);
        assert_eq!(off.v_seq, 4 * verify_toks);
        assert_eq!(off.v_qs, 4 * verify_toks + eff_b);
        assert_eq!(off.v_ss, 4 * verify_toks + 2 * eff_b + 1);
        // Exact formula hardcoded in `onecat_mtp_greedy_prep_sync` and `onecat_mtp_advance_draft`
        assert_eq!(off.seq_slots, 4 * verify_toks + 3 * eff_b + 1);
        let draft_stride = if k > 1 { (k - 1) * eff_b } else { 0 };
        assert_eq!(off.d_pos, off.seq_slots + eff_b);
        assert_eq!(off.d_slot, off.d_pos + draft_stride);
        assert_eq!(off.d_seq, off.d_slot + draft_stride);
        assert_eq!(off.total_len, off.d_seq + draft_stride);
    }
}
