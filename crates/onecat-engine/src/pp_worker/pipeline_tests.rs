// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for PP4xTP4 Micro-Batch Pipelining & Distributed RadixCache Sync.

use onecat_models::StepInput;
use onecat_models::deepseek_v41::{DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K};

use crate::request::TokenLogprobInfo;

use super::adaptive_verify::{
    DSPARK_MAX_CONCURRENCY, STAGING_BLOCKS_PER_SLOT, SpecSlotState, resolve_dspark_draft_width,
    resolve_dspark_verify_k, resolve_step_graph_and_xfer, verify_capture_shapes, verify_graph_key,
};
use super::ib_ring::PpRingSlotTracker;
use super::radix_sync::{
    DistributedRadixTracker, StageRadixReplica, plan_micro_batches, reassemble_standard_results,
    reassemble_standard_with_logprobs, reassemble_verify_results,
};
use super::wire::{
    PpStepWire, PpWireFrame, PrefixControlDelta, STEP_MODE_STANDARD, STEP_MODE_VERIFY6_DSPARK,
    StageReadyReport, StageStepReply, pack_verify_accepts,
};

#[allow(clippy::too_many_arguments)]
fn make_test_step(
    is_pure_decode: bool,
    state_slots: Vec<i32>,
    reset_state_slots: Vec<i32>,
    positions: Vec<i32>,
    seq_lens: Vec<i32>,
    query_start_loc: Vec<i32>,
    block_table: Vec<i32>,
    max_blocks_per_seq: i32,
    engram_prefix_seeds: Vec<[i32; 3]>,
) -> PpStepWire {
    let num_seqs = state_slots.len() as i32;
    let num_tokens = positions.len() as i32;
    let max_kv_len = seq_lens.iter().copied().max().unwrap_or(0);
    PpStepWire {
        input: StepInput {
            lora_adapter_ids: Vec::new(),
            token_ids: vec![42; num_tokens as usize],
            positions,
            slot_mapping: Vec::new(),
            block_table,
            max_blocks_per_seq,
            seq_lens,
            query_start_loc,
            state_slots,
            reset_state_slots,
            logit_token_indices: (0..num_seqs).collect(),
            num_seqs,
            num_tokens,
            max_q_len: if is_pure_decode { 1 } else { num_tokens.max(1) },
            max_kv_len,
            is_pure_decode,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds,
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
        },
        graph_bucket: if is_pure_decode {
            Some(num_seqs as usize)
        } else {
            None
        },
        temperatures: Vec::new(),
        top_ps: Vec::new(),
        top_ks: Vec::new(),
        min_ps: Vec::new(),
        repetition_penalties: Vec::new(),
        presence_penalties: Vec::new(),
        frequency_penalties: Vec::new(),
        logit_bias: Vec::new(),
        token_mask_bitmasks: Vec::new(),
        want_logprobs: Vec::new(),
        top_logprobs: Vec::new(),
        restore_state_copies: Vec::new(),
        save_state_copies: Vec::new(),
        penalty_history_seeds: Vec::new(),
        all_greedy: true,
        seeds: (0..num_seqs as u64).map(|i| i + 7).collect(),
        step_offset: 1,
    }
}

#[test]
fn micro_batch_partitioning_matches_formula_and_stays_balanced() {
    assert!(plan_micro_batches(&[], 4).is_empty());

    assert_eq!(plan_micro_batches(&[0, 1, 2, 3], 4).len(), 4);

    for pp_size in [1usize, 2, 4, 8] {
        for c in 1..=16usize {
            let indices: Vec<usize> = (0..c).collect();
            let slices = plan_micro_batches(&indices, pp_size);
            let expected_mbs = if pp_size > 1 && c >= 2 {
                c.min(pp_size.min(4))
            } else {
                1
            };
            assert_eq!(slices.len(), expected_mbs, "pp_size={pp_size} c={c}");

            let min_len = slices.iter().map(|s| s.seq_indices.len()).min().unwrap();
            let max_len = slices.iter().map(|s| s.seq_indices.len()).max().unwrap();
            assert!(
                max_len - min_len <= 1,
                "unbalanced slices for pp={pp_size} c={c}"
            );

            let mut flat = Vec::new();
            for (i, s) in slices.iter().enumerate() {
                assert_eq!(s.micro_batch_id, i as u32);
                flat.extend_from_slice(&s.seq_indices);
            }
            assert_eq!(flat, indices);
        }
    }
}

#[test]
fn micro_batch_reassembly_is_strict_original_order_and_rejects_corruption() {
    for c in [4usize, 5, 6, 7, 8, 12] {
        let indices: Vec<usize> = (0..c).collect();
        let slices = plan_micro_batches(&indices, 4);

        // Build per-micro-batch standard and verify replies, then deliver in REVERSED order
        // to prove reassembly strictly restores original sequence indices 0..c!
        let mut std_replies: Vec<(u32, Vec<i32>)> = slices
            .iter()
            .map(|s| {
                let toks = s.seq_indices.iter().map(|&idx| 1000 + idx as i32).collect();
                (s.micro_batch_id, toks)
            })
            .collect();
        std_replies.reverse();

        let assembled = reassemble_standard_results(c, &slices, &std_replies).unwrap();
        let expected: Vec<i32> = (0..c).map(|i| 1000 + i as i32).collect();
        assert_eq!(assembled, expected);

        let mut ver_replies: Vec<(u32, Vec<Vec<i32>>)> = slices
            .iter()
            .map(|s| {
                let seqs = s
                    .seq_indices
                    .iter()
                    .map(|&idx| vec![200 + idx as i32, 300 + idx as i32])
                    .collect();
                (s.micro_batch_id, seqs)
            })
            .collect();
        ver_replies.reverse();

        let assembled_ver = reassemble_verify_results(c, &slices, &ver_replies).unwrap();
        let expected_ver: Vec<Vec<i32>> = (0..c)
            .map(|i| vec![200 + i as i32, 300 + i as i32])
            .collect();
        assert_eq!(assembled_ver, expected_ver);

        // Duplicate micro_batch_id MUST fail closed.
        let mut dup = std_replies.clone();
        dup[0].0 = dup[1].0;
        assert!(reassemble_standard_results(c, &slices, &dup).is_err());

        // Unknown micro_batch_id MUST fail closed.
        let mut bad_id = std_replies.clone();
        bad_id[0].0 = 99;
        assert!(reassemble_standard_results(c, &slices, &bad_id).is_err());

        // Truncated token slice MUST fail closed.
        let mut bad_len = std_replies;
        bad_len[0].1.pop();
        assert!(reassemble_standard_results(c, &slices, &bad_len).is_err());
    }
}

#[test]
fn wire_codec_roundtrips_micro_batch_id_and_prefix_control_deltas() {
    let deltas = vec![
        PrefixControlDelta::AllocateBlocks {
            seq_id: 11,
            block_ids: vec![4, 5, 6],
        },
        PrefixControlDelta::PinPrefixHit {
            seq_id: 12,
            cached_block_ids: vec![4, 5],
            cached_tokens: 32,
            engram_seeds: [101, 202, 303],
        },
        PrefixControlDelta::EvictBlocks {
            block_ids: vec![6, 7],
        },
        PrefixControlDelta::ReleaseSeq { seq_id: 11 },
    ];
    let step = make_test_step(
        true,
        vec![0, 1],
        Vec::new(),
        vec![15, 20],
        vec![16, 21],
        vec![0, 1, 2],
        vec![4, 5, 6, 7],
        2,
        Vec::new(),
    );
    let frame = PpWireFrame {
        step,
        mode: STEP_MODE_VERIFY6_DSPARK,
        micro_batch_id: 3,
        commit_slots: vec![0],
        commit_accept_idx: vec![2],
        kv_copy_src: vec![90],
        kv_copy_dst: vec![12],
        prefix_deltas: deltas.clone(),
    };
    let decoded = PpWireFrame::decode(&frame.encode()).unwrap();
    assert_eq!(decoded.mode, STEP_MODE_VERIFY6_DSPARK);
    assert_eq!(decoded.micro_batch_id, 3);
    assert_eq!(decoded.prefix_deltas, deltas);

    // Tagged StageStepReply round-trips for Standard, PrefillDspark, and Verify6Dspark.
    let replies = [
        (
            0u32,
            StageStepReply::Standard {
                tokens: vec![10, 20, 30],
                logprobs: Vec::new(),
            },
        ),
        (
            2u32,
            StageStepReply::PrefillDspark {
                tokens: vec![5, 6],
                drafts: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                logprobs: Vec::new(),
            },
        ),
        (
            3u32,
            StageStepReply::Verify6Dspark {
                accepted_counts: vec![3, 1],
                accepted_tokens: vec![11, 12, 13, 21],
                new_drafts: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                logprobs: Vec::new(),
            },
        ),
    ];
    for (mb_id, rep) in replies {
        let raw = rep.encode_tagged(mb_id);
        let (dec_id, dec_rep) = StageStepReply::decode_tagged(&raw).unwrap();
        assert_eq!(dec_id, mb_id);
        assert_eq!(dec_rep, rep);
    }
}

#[test]
fn four_stage_cluster_multi_turn_prefix_hit_and_eviction_consistency() {
    const BLOCK_SIZE: usize = 16;
    let mut tracker = DistributedRadixTracker::new(BLOCK_SIZE);
    let mut stages: [StageRadixReplica; 4] = Default::default();

    let broadcast_and_apply = |step: PpStepWire,
                               mb_id: u32,
                               tracker: &mut DistributedRadixTracker,
                               stages: &mut [StageRadixReplica; 4]|
     -> Vec<PrefixControlDelta> {
        let deltas = tracker.observe_step(&step);
        let frame = PpWireFrame {
            step,
            mode: STEP_MODE_STANDARD,
            micro_batch_id: mb_id,
            commit_slots: Vec::new(),
            commit_accept_idx: Vec::new(),
            kv_copy_src: Vec::new(),
            kv_copy_dst: Vec::new(),
            prefix_deltas: deltas.clone(),
        };
        // Stage 0 applies directly; Stages 1..3 decode from the piggybacked step frame (0 extra RTT).
        stages[0].apply_deltas(&frame.prefix_deltas).unwrap();
        let wire_bytes = frame.encode();
        for stage in &mut stages[1..] {
            let dec = PpWireFrame::decode(&wire_bytes).unwrap();
            assert_eq!(dec.micro_batch_id, mb_id);
            stage.apply_deltas(&dec.prefix_deltas).unwrap();
        }
        let d0 = stages[0].state_digest();
        for (idx, st) in stages.iter().enumerate().skip(1) {
            assert_eq!(
                st.state_digest(),
                d0,
                "stage {idx} RadixCache diverged from Stage 0"
            );
            assert_eq!(st, &stages[0]);
        }
        deltas
    };

    // Turn 1: Cold prefill (40 tokens -> 3 blocks [10, 11, 12], start_pos = 0).
    let turn1_prefill = make_test_step(
        false,
        vec![0],
        vec![0],
        (0..40).collect(),
        vec![40],
        vec![0, 40],
        vec![10, 11, 12, -1],
        4,
        vec![[0, 0, 0]],
    );
    let d1 = broadcast_and_apply(turn1_prefill, 0, &mut tracker, &mut stages);
    assert_eq!(
        d1,
        vec![PrefixControlDelta::AllocateBlocks {
            seq_id: 1,
            block_ids: vec![10, 11, 12],
        }]
    );

    // Turn 1 Decode crossing block boundary (seq_len 49 -> allocates block 13).
    let turn1_decode_grow = make_test_step(
        true,
        vec![0],
        Vec::new(),
        vec![48],
        vec![49],
        vec![0, 1],
        vec![10, 11, 12, 13],
        4,
        Vec::new(),
    );
    let d2 = broadcast_and_apply(turn1_decode_grow, 0, &mut tracker, &mut stages);
    assert_eq!(
        d2,
        vec![PrefixControlDelta::AllocateBlocks {
            seq_id: 1,
            block_ids: vec![13],
        }]
    );

    // Turn 2: Multi-turn follow-up on slot 0 automatically emits ReleaseSeq(1) on reset,
    // hits cached prefix blocks [10, 11] (32 tokens), and allocates [14].
    let turn2_hit = make_test_step(
        false,
        vec![0],
        vec![0],
        (32..44).collect(),
        vec![44],
        vec![0, 12],
        vec![10, 11, 14, -1],
        4,
        vec![[101, 202, 303]],
    );
    let d3 = broadcast_and_apply(turn2_hit, 0, &mut tracker, &mut stages);
    assert_eq!(
        d3,
        vec![
            PrefixControlDelta::ReleaseSeq { seq_id: 1 },
            PrefixControlDelta::PinPrefixHit {
                seq_id: 2,
                cached_block_ids: vec![10, 11],
                cached_tokens: 32,
                engram_seeds: [101, 202, 303],
            },
            PrefixControlDelta::AllocateBlocks {
                seq_id: 2,
                block_ids: vec![14],
            },
        ]
    );
    assert!(!stages[3].seq_blocks.contains_key(&1));
    assert_eq!(stages[3].seq_cached_tokens.get(&2), Some(&32));
    assert_eq!(stages[3].seq_engram_seeds.get(&2), Some(&[101, 202, 303]));
    assert_eq!(stages[3].block_pin_refs.get(&10), Some(&1));
    assert_eq!(stages[3].block_pin_refs.get(&11), Some(&1));

    // Turn 3: Concurrent cold prefill on slot 1 evicts unpinned blocks [12, 13] and allocates [12, 13, 15].
    let turn3_evict = make_test_step(
        false,
        vec![1],
        vec![1],
        (0..40).collect(),
        vec![40],
        vec![0, 40],
        vec![12, 13, 15, -1],
        4,
        vec![[0, 0, 0]],
    );
    let d4 = broadcast_and_apply(turn3_evict, 1, &mut tracker, &mut stages);
    assert_eq!(
        d4,
        vec![
            PrefixControlDelta::EvictBlocks {
                block_ids: vec![12, 13],
            },
            PrefixControlDelta::AllocateBlocks {
                seq_id: 3,
                block_ids: vec![12, 13, 15],
            },
        ]
    );

    // Final invariant: all 4 stages have identical blocks, pin refcounts, seeds, and digests!
    for st in &stages {
        assert!(!st.seq_blocks.contains_key(&1));
        assert_eq!(st.seq_blocks.get(&2), Some(&vec![10, 11, 14]));
        assert_eq!(st.seq_blocks.get(&3), Some(&vec![12, 13, 15]));
        assert!(st.resident_blocks.contains(&10));
        assert!(st.resident_blocks.contains(&15));
        assert_eq!(st.applied_deltas, 7);
    }
}

#[test]
fn stage_radix_replica_evicts_released_sequences_without_unbounded_growth() {
    let mut tracker = DistributedRadixTracker::new(16);
    let mut replica = StageRadixReplica::default();

    for turn in 0..50usize {
        let step = make_test_step(
            false,
            vec![0],
            vec![0],
            (0..32).collect(),
            vec![32],
            vec![0, 32],
            vec![(turn % 8) as i32, ((turn + 1) % 8) as i32],
            2,
            vec![[0, 0, 0]],
        );
        let deltas = tracker.observe_step(&step);
        replica.apply_deltas(&deltas).unwrap();
        assert_eq!(
            replica.seq_blocks.len(),
            1,
            "StageRadixReplica leaked prior sequence metadata at turn {turn}"
        );
    }
    if let Some(delta) = tracker.release_slot(0) {
        replica.apply_deltas(&[delta]).unwrap();
    }
    assert!(replica.seq_blocks.is_empty());
    assert!(replica.seq_cached_tokens.is_empty());
    assert!(replica.seq_engram_seeds.is_empty());
}

#[test]
fn staging_ring_prelaunches_across_16_token_kv_block_boundaries_without_abort() {
    const BLOCK_SIZE: usize = 16;
    const STAGING_BASE: i32 = 1000;
    const SLOT: i32 = 3;
    const DCP_SIZE: usize = 4;
    let cap = STAGING_BLOCKS_PER_SLOT;
    assert_eq!(cap, 8);

    let mut st = SpecSlotState::default();
    let mut known_blocks = vec![10]; // Only logical block 0 [0..15] allocated so far.

    // Round 1: pos=13, draft_k=5 touches [13..18] -> crosses into logical block 1 (DCP shard 1).
    assert!(st.can_prelaunch_blocks(13, 5, BLOCK_SIZE, cap, &known_blocks));
    let s1 = st
        .allocate_staging_block(STAGING_BASE, SLOT, cap, 1, DCP_SIZE)
        .unwrap();
    assert_eq!((s1 as usize) % DCP_SIZE, 1);

    // Round 2 (in-flight prelaunch BEFORE scheduler allocates block 1):
    // pos=19, draft_k=5 touches [19..24] inside logical block 1 (reuses s1, needed=0).
    assert!(st.can_prelaunch_blocks(19, 5, BLOCK_SIZE, cap, &known_blocks));
    assert_eq!(
        st.allocate_staging_block(STAGING_BASE, SLOT, cap, 1, DCP_SIZE),
        Some(s1)
    );

    // Round 3 (still BEFORE scheduler catches up):
    // pos=29, draft_k=5 touches [29..34] -> crosses into logical block 2 (DCP shard 2).
    assert!(st.can_prelaunch_blocks(29, 5, BLOCK_SIZE, cap, &known_blocks));
    let s2 = st
        .allocate_staging_block(STAGING_BASE, SLOT, cap, 2, DCP_SIZE)
        .unwrap();
    assert_eq!((s2 as usize) % DCP_SIZE, 2);
    assert_ne!(s2, s1);

    // Round 4: crosses into logical block 3 (DCP shard 3) while blocks 1 and 2 are STILL live!
    assert!(st.can_prelaunch_blocks(45, 5, BLOCK_SIZE, cap, &known_blocks));
    let s3 = st
        .allocate_staging_block(STAGING_BASE, SLOT, cap, 3, DCP_SIZE)
        .unwrap();
    assert_eq!((s3 as usize) % DCP_SIZE, 3);

    // Prune unreached logical block 3 if round 4 rejected before pos=48.
    st.prune_unreached(46, BLOCK_SIZE);
    assert!(st.staged_block_for(3).is_none());
    assert_eq!(st.staged_block_for(1), Some(s1));
    assert_eq!(st.staged_block_for(2), Some(s2));

    // Scheduler catches up and allocates real physical blocks 13 (mod 4 == 1) and 14 (mod 4 == 2).
    known_blocks.push(13);
    known_blocks.push(14);
    let mut src = Vec::new();
    let mut dst = Vec::new();
    st.drain_ready_copies(&known_blocks, &mut src, &mut dst);
    assert_eq!(src, vec![s1, s2]);
    assert_eq!(dst, vec![13, 14]);
    assert_eq!(st.free_staging_blocks(cap), cap);
}

#[test]
fn pp_ring_slot_tracker_rotates_double_buffered_slots_independently() {
    let mut tracker = PpRingSlotTracker::default();
    let expected = [
        (0usize, false),
        (1usize, false),
        (0usize, true),
        (1usize, true),
        (0usize, true),
        (1usize, true),
    ];
    for (step_gen, &(exp_slot, exp_wait)) in expected.iter().enumerate() {
        let (slot, wait_prev) = tracker.next_send_slot();
        assert_eq!(
            (slot, wait_prev),
            (exp_slot, exp_wait),
            "send step_gen={step_gen}"
        );
        assert_eq!(tracker.active_send_slots()[slot], Some(step_gen as u64));
        tracker.complete_send_slot(slot);
        assert_eq!(tracker.active_send_slots()[slot], None);
    }
    // Recv ring starts independently at gen 0 without colliding with send ring.
    assert_eq!(tracker.next_recv_slot(), (0, false));
    assert_eq!(tracker.next_recv_slot(), (1, false));
    assert_eq!(tracker.next_recv_slot(), (0, true));
    assert_eq!(tracker.active_recv_slots(), [Some(2), Some(1)]);
    tracker.complete_recv_slot(1);
    assert_eq!(tracker.active_recv_slots(), [Some(2), None]);
}

#[test]
fn adaptive_verify_1690_track_a_vs_track_b_and_full_cudagraph_coverage() {
    // Track A (`--no-spec-dynamic`, spec_dynamic=false): exact Fixed-K draft=5, verify_k=6 for C=1..16.
    for b in 1..=DSPARK_MAX_CONCURRENCY {
        assert_eq!(resolve_dspark_draft_width(b, false), DSPARK_BLOCK_SIZE);
        assert_eq!(resolve_dspark_verify_k(b, false), DSPARK_VERIFY_K);
    }

    // Track B (`spec_dynamic=true`): exact #1690 breakpoints B=1:5, 2:5, 4:4, 8:3, 16:2.
    let expected_b_draft = [
        (1usize, 5usize),
        (2, 5),
        (3, 5),
        (4, 4),
        (7, 4),
        (8, 3),
        (12, 3),
        (15, 3),
        (16, 2),
    ];
    for (b, exp_draft) in expected_b_draft {
        assert_eq!(resolve_dspark_draft_width(b, true), exp_draft, "b={b}");
        assert_eq!(resolve_dspark_verify_k(b, true), exp_draft + 1, "b={b}");
    }

    // Verify 100% CUDA Graph hit + async IB ring eligibility across C=1..=16 on PP=4
    // for BOTH Track A and Track B!
    for spec_dynamic in [false, true] {
        let shapes = verify_capture_shapes(spec_dynamic);
        for c in 1..=DSPARK_MAX_CONCURRENCY {
            let vk = resolve_dspark_verify_k(c, spec_dynamic);
            let indices: Vec<usize> = (0..c).collect();
            let slices = plan_micro_batches(&indices, 4);
            if c >= 4 {
                assert_eq!(slices.len(), 4, "PP=4 must saturate 4 MBs at C={c}");
            }
            for s in &slices {
                let vb = s.seq_indices.len();
                let cap_vb = shapes
                    .iter()
                    .filter(|&&(_, cap_vk)| cap_vk == vk)
                    .map(|&(cap_vb, _)| cap_vb)
                    .filter(|&cap_vb| cap_vb >= vb)
                    .min()
                    .unwrap_or_else(|| {
                        panic!("missing verify graph shape for spec_dynamic={spec_dynamic} c={c} vb={vb} vk={vk}")
                    });

                let mut step = make_test_step(
                    false,
                    vec![0; vb],
                    Vec::new(),
                    vec![0; vb * vk],
                    vec![vk as i32; vb],
                    (0..=vb).map(|i| (i * vk) as i32).collect(),
                    vec![0; vb],
                    1,
                    Vec::new(),
                );
                step.input.max_q_len = vk as i32;
                step.graph_bucket = Some(cap_vb);
                let frame = PpWireFrame {
                    step,
                    mode: STEP_MODE_VERIFY6_DSPARK,
                    micro_batch_id: s.micro_batch_id,
                    commit_slots: Vec::new(),
                    commit_accept_idx: Vec::new(),
                    kv_copy_src: Vec::new(),
                    kv_copy_dst: Vec::new(),
                    prefix_deltas: Vec::new(),
                };
                let (gkey, xfer, is_async) = resolve_step_graph_and_xfer(
                    &frame,
                    |_| false,
                    |qvb, qvk| shapes.contains(&(qvb, qvk)),
                );
                assert_eq!(gkey, Some((verify_graph_key(cap_vb, vk), cap_vb)));
                assert_eq!(xfer, (cap_vb * vk) as i32);
                assert!(is_async, "C={c} vb={vb} vk={vk} must stay on async IB ring");
            }
        }
    }
}

#[test]
fn stage_ready_report_and_variable_verify_k_accept_packing_roundtrip() {
    let rep = StageReadyReport {
        usable_kv_blocks: 4096,
        usable_gdn_slots: 64,
        num_prefix_slots: 64,
        graph_max_kv_len: 16384,
        captured_buckets: vec![1, 2, 4, 8, 16],
        captured_verify_buckets: vec![1, 2, 4, 8],
        captured_verify_shapes: verify_capture_shapes(true),
        has_dspark: true,
        boot_s: 1.5,
        pread_h2d_s: 2.0,
        broadcast_s: 0.1,
        repack_s: 0.4,
        graph_s: 3.2,
        total_file_bytes: 12_345_678,
    };
    let dec = StageReadyReport::decode(&rep.encode()).unwrap();
    assert_eq!(dec.captured_verify_shapes, rep.captured_verify_shapes);
    assert_eq!(dec.captured_verify_buckets, rep.captured_verify_buckets);
    assert_eq!(dec.usable_kv_blocks, rep.usable_kv_blocks);
    assert_eq!(dec.num_prefix_slots, 64);

    // Variable verify_k=3 (C=16 Track B) accept packing with b=2 sequences.
    let mut step = make_test_step(
        false,
        vec![2, 5],
        Vec::new(),
        vec![10, 11, 12, 20, 21, 22],
        vec![13, 23],
        vec![0, 3, 6],
        vec![0, 1],
        1,
        Vec::new(),
    );
    step.input.max_q_len = 3;
    let raw_counts = [2, 3];
    let raw_tokens = [101, 102, 103, 201, 202, 203];
    let (acc_cnts, acc_toks, anc_toks, anc_pos, anc_slots, ctx_slots, ctx_pos) =
        pack_verify_accepts(&step, &raw_counts, &raw_tokens, 2, 3);
    assert_eq!(acc_cnts, vec![2, 3]);
    assert_eq!(acc_toks, vec![101, 102, 201, 202, 203]);
    assert_eq!(anc_toks, vec![102, 203]);
    assert_eq!(anc_pos, vec![12, 23]);
    assert_eq!(anc_slots, vec![2, 5]);
    assert_eq!(ctx_slots, vec![2, 2, -1, 5, 5, 5]);
    assert_eq!(ctx_pos, vec![10, 11, 0, 20, 21, 22]);
}

#[test]
fn micro_batch_reassembly_preserves_logprobs_and_empty_fast_path() {
    let indices: Vec<usize> = (0..6).collect();
    let slices = plan_micro_batches(&indices, 4);

    // Empty logprobs across all micro-batches -> None (0-overhead fast path).
    let mut empty_replies: Vec<_> = slices
        .iter()
        .map(|s| {
            let toks = s.seq_indices.iter().map(|&idx| 500 + idx as i32).collect();
            (s.micro_batch_id, toks, Vec::new())
        })
        .collect();
    empty_replies.reverse();
    let (toks, lps) = reassemble_standard_with_logprobs(6, &slices, &empty_replies).unwrap();
    assert_eq!(toks, vec![500, 501, 502, 503, 504, 505]);
    assert!(lps.is_none());

    // Mixed Some/None logprobs delivered in reversed micro-batch order restore exact order.
    let mut lp_replies: Vec<_> = slices
        .iter()
        .map(|s| {
            let toks = s.seq_indices.iter().map(|&idx| 500 + idx as i32).collect();
            let mb_lps = s
                .seq_indices
                .iter()
                .map(|&idx| {
                    if idx.is_multiple_of(2) {
                        Some(TokenLogprobInfo {
                            logprob: -(idx as f32) * 0.25,
                            top_logprobs: vec![(500 + idx as i32, -(idx as f32) * 0.25)],
                        })
                    } else {
                        None
                    }
                })
                .collect();
            (s.micro_batch_id, toks, mb_lps)
        })
        .collect();
    lp_replies.reverse();
    let (toks2, lps2) = reassemble_standard_with_logprobs(6, &slices, &lp_replies).unwrap();
    assert_eq!(toks2, vec![500, 501, 502, 503, 504, 505]);
    let lps2 = lps2.unwrap();
    assert_eq!(lps2.len(), 6);
    for (idx, opt) in lps2.iter().enumerate() {
        if idx.is_multiple_of(2) {
            let info = opt.as_ref().unwrap();
            assert_eq!(info.logprob.to_bits(), (-(idx as f32) * 0.25).to_bits());
            assert_eq!(
                info.top_logprobs,
                vec![(500 + idx as i32, -(idx as f32) * 0.25)]
            );
        } else {
            assert!(opt.is_none());
        }
    }

    // Mismatched logprobs length in a micro-batch must fail closed.
    let mut bad = lp_replies;
    bad[0].2.push(None);
    assert!(reassemble_standard_with_logprobs(6, &slices, &bad).is_err());
}
