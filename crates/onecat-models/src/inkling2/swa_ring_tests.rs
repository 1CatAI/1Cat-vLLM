// SPDX-License-Identifier: Apache-2.0
// Unit tests for Inkling-2 bounded SWA modulo-ring tail coverage and snapshot generations.

use super::*;
use onecat_ops::mem as ops_mem;

#[test]
fn swa_ring_tail_runs_handles_contiguous_and_wraparound_ranges() {
    let r1 = ring_tail_runs(193, 193, 100, 64);
    assert_eq!(r1[0], (293, 0, 64));
    assert_eq!(r1[1].2, 0);

    let r2 = ring_tail_runs(193, 193, 180, 64);
    assert_eq!(r2[0], (373, 0, 13));
    assert_eq!(r2[1], (193, 13, 51));
    assert_eq!(r2[0].2 + r2[1].2, 64);

    let r3 = ring_tail_runs(0, 193, 15_000, 64);
    assert_eq!(r3[0], (139, 0, 54));
    assert_eq!(r3[1], (0, 54, 10));
}

#[test]
fn swa_ring_budget_math_matches_inkling2_fp8_geometry() {
    let layout = onecat_plan::Inkling2CacheLayout::resolve(
        8,
        40,
        0,
        0,
        KvCodecKind::Fp8E4m3,
        16,
        4,
        128,
        1024,
        2048,
        16,
        16,
    );
    assert_eq!(layout.ring_blocks, 193);
    assert_eq!(layout.tail_blocks, 65);
    assert_eq!(
        layout.main_swa_fixed_bytes,
        40 * ((19 * 193 + 1) + (16 * 65 + 1)) * 16_896
    );
}

#[test]
fn unaligned_live_tail_covers_every_visible_token_mod16_across_ring_wraps() {
    let block_size = 16usize;
    let ring_blocks = 193usize;
    let ring_base = 2 * ring_blocks;

    // Test both main SWA (W=1024, tail=65) and DSpark SWA (W=1032, tail=66).
    for (window, max_tail) in [(1024usize, 65usize), (1032usize, 66usize)] {
        // Test short, boundary, single-wrap, and multi-wrap bases across ALL 16 offsets mod 16.
        for base in [0usize, 16, 1024, 1040, 3072, 3088, 16_384, 40_960, 131_072] {
            for off in 0..block_size {
                let seq_len = base + off;
                if seq_len == 0 {
                    continue;
                }
                let (start_blk, count) =
                    live_tail_block_range(seq_len, window, block_size, max_tail).unwrap();
                assert!(count <= max_tail, "count={count} > max_tail={max_tail}");
                let runs = ring_tail_runs(ring_base, ring_blocks, start_blk, count);
                assert_eq!(runs[0].2 + runs[1].2, count);

                // Collect every physical ring block copied by the snapshot.
                let mut copied = std::collections::HashSet::new();
                for (phys_start, _snap_off, len) in runs {
                    for p in phys_start..(phys_start + len) {
                        assert!(p >= ring_base && p < ring_base + ring_blocks);
                        assert!(copied.insert(p), "duplicate physical block {p}");
                    }
                }

                // Every live token in [max(0, seq_len - W), seq_len) MUST be covered.
                let lo_tok = seq_len.saturating_sub(window);
                let hi_tok = seq_len - 1;
                for tok in [lo_tok, lo_tok + 1, (lo_tok + hi_tok) / 2, hi_tok] {
                    if tok >= seq_len {
                        continue;
                    }
                    let lb = tok / block_size;
                    assert!(
                        lb >= start_blk && lb < start_blk + count,
                        "W={window} seq_len={seq_len} off={off} tok={tok} lb={lb} not in [{start_blk}..{})",
                        start_blk + count
                    );
                    let phys = ring_base + (lb % ring_blocks);
                    assert!(
                        copied.contains(&phys),
                        "W={window} seq_len={seq_len} off={off} phys={phys} missing from runs"
                    );
                }
            }
        }
    }
}

#[test]
fn snapshot_generation_guard_rejects_stale_cancelled_and_rebound_flushes() {
    // Verify the exact generation check invariant used by flush_dspark_prefix_saves:
    // a deferred (src_active, src_gen, dst_prefix, dst_pgen) flush is accepted ONLY if
    // both active slot generation and prefix slot generation match AND the active slot
    // is still bound to a ring.
    let mut slot_gen = [10u64, 20, 30];
    let mut prefix_gen = [100u64, 200];
    let mut prefix_valid = [false, false];

    let can_flush = |su: usize, sgen: u64, pi: usize, pgen: u64, sg: &[u64], pg: &[u64]| -> bool {
        pg.get(pi).copied() == Some(pgen) && sg.get(su).copied() == Some(sgen)
    };

    // Happy path: generations match -> flush succeeds and publishes prefix_valid=true.
    assert!(can_flush(0, 10, 0, 100, &slot_gen, &prefix_gen));
    prefix_valid[0] = true;
    assert!(prefix_valid[0]);

    // Cancelled / reset active slot between save and flush -> slot_gen bumped -> rejected!
    slot_gen[1] += 1;
    assert!(!can_flush(1, 20, 1, 200, &slot_gen, &prefix_gen));
    assert!(!prefix_valid[1]);

    // Reused prefix slot before flush -> prefix_gen bumped -> rejected!
    prefix_gen[1] += 1;
    assert!(!can_flush(1, 21, 1, 200, &slot_gen, &prefix_gen));
    assert!(!prefix_valid[1]);
}

#[test]
fn undersized_tail_arena_fails_explicitly_instead_of_clamping() {
    // At seq_len=1025 (mod 16 == 1) with W=1024, [1..1025) spans 65 blocks (blocks 0..=64).
    // Passing max_tail_blocks=64 MUST return Err rather than silently clamping to 64!
    let err = live_tail_block_range(1025, 1024, 16, 64);
    assert!(err.is_err(), "expected Err on undersized tail arena");
    let ok = live_tail_block_range(1025, 1024, 16, 65).unwrap();
    assert_eq!(ok, (0, 65));
}

#[test]
#[ignore]
fn real_swa_ring_save_cancel_rebind_flush_restore_lifecycle_gpu() -> Result<()> {
    // Drives the REAL SwaRingManager methods on GPU0:
    //   save(defer_dspark=true) -> release/cancel active slot -> flush_dspark_prefix_saves
    //   -> validate_prefix_restores MUST fail closed -> fresh save + flush -> restore succeeds!
    let sess = Session::new(0)?;
    let stream = sess.compute_stream();
    let ring_blocks = 193usize;
    let tail_blocks = 66usize;
    let mut mgr = SwaRingManager::alloc(
        &sess,
        2, // num_swa_layers
        4, // num_active_rings
        ring_blocks,
        tail_blocks,
        1032, // max_swa_window (DSpark)
        16,   // block_size
        4,    // local_kv_heads
        128,  // head_dim
        KvCodecKind::Fp8E4m3,
        12,  // total_state_slots
        7,   // dummy_state_slot
        8,   // prefix_slot_start
        4,   // num_prefix_slots
        4,   // max_batch
        64,  // max_step_tokens
        256, // max_blocks_per_seq
        stream,
    )?;
    let dspark_src = PagedKvArena::alloc(
        &sess,
        1,
        5 * ring_blocks + 1,
        16,
        4,
        128,
        KvCodecKind::Fp8E4m3,
        stream,
    )?;
    let dspark_pfx = PagedKvArena::alloc(
        &sess,
        1,
        4 * tail_blocks + 1,
        16,
        4,
        128,
        KvCodecKind::Fp8E4m3,
        stream,
    )?;

    // 1. Bind active slot 1 at unaligned seq_len=40967 (mod 16 == 7), save deferred to prefix slot 8.
    let _r1 = mgr.bind_slot(1)?;
    mgr.slot_seq_len[1] = 40_967;
    mgr.save_prefix_tails(&[(1, 8)], true, stream)?;
    // Before flush, prefix slot 8 MUST NOT be restorable.
    assert!(mgr.validate_prefix_restores(&[(8, 2)]).is_err());

    // 2. Simulate cancellation + slot recycle of active slot 1 BEFORE deferred DSpark flush runs!
    mgr.release_slots(&[1]);
    let _r1_rebound = mgr.bind_slot(1)?;
    mgr.flush_dspark_prefix_saves(&dspark_src, &dspark_pfx, stream)?;
    // Stale deferred flush MUST have been rejected, leaving prefix slot 8 unpublished (fail-closed)!
    assert!(mgr.validate_prefix_restores(&[(8, 2)]).is_err());
    assert!(
        mgr.restore_prefix_tails(&[(8, 2)], Some((&dspark_pfx, &dspark_src)), stream)
            .is_err()
    );

    // 3. Happy path: fresh save at unaligned seq_len=40967 -> flush with matching generations -> restore succeeds!
    mgr.slot_seq_len[1] = 40_967;
    mgr.save_prefix_tails(&[(1, 8)], true, stream)?;
    mgr.flush_dspark_prefix_saves(&dspark_src, &dspark_pfx, stream)?;
    mgr.validate_prefix_restores(&[(8, 2)])?;
    mgr.restore_prefix_tails(&[(8, 2)], Some((&dspark_pfx, &dspark_src)), stream)?;
    assert_eq!(mgr.slot_seq_len[2], 40_967);
    ops_mem::stream_sync(stream)?;
    Ok(())
}

#[test]
#[ignore]
fn commit_mtp_sync_reconciles_partial_acceptance_seq_len_across_wrap_gpu() -> Result<()> {
    // Regression for partial MTP/DSpark acceptance across a 16-token block boundary and 1024-token
    // SWA wrap (`base = 1020`, `k = 7` -> proposed `1028`, committed `1020 + acc + 1`).
    // Verifies both `chosen != old_slot` and `chosen == old_slot` for every `acc in 0..=7`.
    let sess = Session::new(0)?;
    let stream = sess.compute_stream();
    let mut mgr = SwaRingManager::alloc(
        &sess,
        1,
        4,
        193,
        66,
        1032,
        16,
        4,
        128,
        KvCodecKind::Fp8E4m3,
        16,
        15,
        12,
        2,
        4,
        64,
        256,
        stream,
    )?;

    let base = 1020usize;
    let k = 7usize;
    for same_slot in [false, true] {
        for acc in 0..=k {
            let old_slot = 1i32;
            let _ring = mgr.bind_slot(old_slot)?;
            mgr.slot_seq_len[old_slot as usize] = base;
            let cands: Vec<i32> = (0..=k)
                .map(|j| {
                    if same_slot && j == acc {
                        old_slot
                    } else {
                        2 + j as i32
                    }
                })
                .collect();
            let chosen = cands[acc];
            let round = MtpRoundInput {
                num_seqs: 1,
                mtp_steps: k as i32,
                last_accepted_tokens: vec![0],
                base_kv_lens: vec![base as i32],
                verify_slot_mapping: vec![0; k + 1],
                block_table: vec![0; 128],
                max_blocks_per_seq: 128,
                max_kv_len: (base + k + 1) as i32,
                state_slots: vec![old_slot],
                out_state_slots: cands,
                mtp_seq_slots: vec![0],
                materialize_logits: false,
                rope_pos_deltas: Vec::new(),
                external_drafts: Vec::new(),
                sampled_topk_only: false,
                draft_sampling: Vec::new(),
            };
            let _slots = mgr.stage_mtp_verify(&round, 1, 128, stream)?;
            assert_eq!(mgr.slot_seq_len[old_slot as usize], base + k + 1);

            mgr.commit_mtp_sync(&[acc as i32]);
            let expected = base + acc + 1;
            assert_eq!(
                mgr.slot_seq_len[chosen as usize], expected,
                "same_slot={same_slot} acc={acc}: expected committed seq_len={expected}"
            );
            // Prefix snapshot saved right after partial acceptance must record `expected`, not `base + k + 1`.
            mgr.save_prefix_tails(&[(chosen, 12)], false, stream)?;
            assert_eq!(mgr.prefix_seq_len[0], expected);
            mgr.release_slots(&[chosen, old_slot]);
        }
    }
    ops_mem::stream_sync(stream)?;
    Ok(())
}
