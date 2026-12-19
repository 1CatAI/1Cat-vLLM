// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Unit tests for `HybridGdnPool` physical/logical slot decoupling:
// proves 1000-round zero-leak physical slot invariance under C=64 with MTP/DFlash2 verify,
// preemption, all-finished waves, partial finishes, and prefix-cache save/restore.

use std::collections::{HashMap, VecDeque};

use super::{
    GdnReplayTracker, GdnSlotMapper, compute_dynamic_prefix_gdn_slots,
    compute_dynamic_prefix_gdn_slots_with_kv_floor, compute_prefix_gdn_slots,
    verify_replay_dims_eligible,
};

/// Deterministic LCG so stress tests are 100% reproducible without external RNG crates.
struct Lcg(u64);
impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn gen_range(&mut self, bound: usize) -> usize {
        (self.next_u32() as usize) % bound
    }
}

#[test]
fn decoupled_slot_mapper_preserves_invariants_across_1000_c64_rounds_preemption_and_prefix() {
    // Qwen4 / DFlash2-7 C=64 sizing:
    //   phys_usable = max_batch + 4 = 68
    //   logical_usable = max(68, 64 * (7 + 2) + 4) = 580  (8.5x more logical slots than physical!)
    //   prefix_slots = 16
    let max_batch = 64usize;
    let spec_k1 = 8usize; // DFlash2-7 -> K+1 = 8
    let phys_usable = max_batch + 4;
    let logical_usable = phys_usable.max(max_batch * (spec_k1 + 1) + 4);
    let prefix_slots = 16usize;

    let mut mapper = GdnSlotMapper::new(logical_usable, phys_usable, prefix_slots);
    assert!(mapper.is_decoupled());
    assert_eq!(mapper.free_phys_count(), phys_usable);
    assert_eq!(mapper.active_phys_count(), 0);
    assert_eq!(
        mapper.translate(mapper.logical_dummy()),
        mapper.phys_dummy()
    );
    assert_eq!(
        mapper.translate(mapper.logical_prefix_start()),
        mapper.phys_prefix_start()
    );
    assert_eq!(
        mapper.translate(mapper.logical_prefix_start() + 15),
        mapper.phys_prefix_start() + 15
    );
    mapper.assert_invariants().unwrap();

    // Simulate scheduler's logical FIFO pool + physical state tag verification (ensures
    // every live sequence retains its EXACT physical slot content across arbitrary swaps!).
    let mut free_logical: VecDeque<i32> = (0..logical_usable as i32).collect();
    // Active sequences: (seq_id, logical_slot, expected_phys_slot)
    let mut running: Vec<(u64, i32, i32)> = Vec::new();
    // Simulated physical memory tag per physical slot + prefix slots
    let mut phys_mem_tag: Vec<u64> = vec![0; mapper.phys_total()];
    let mut prefix_saved_tag: HashMap<i32, u64> = HashMap::new();
    let mut next_seq_id = 1u64;
    let mut rng = Lcg(0x1CA7_C0DE_2026);

    for round in 0..1000usize {
        // 1. Admit new requests (either fresh zero_slots or prefix-cache restore) up to C=64.
        let target_add = if running.len() < max_batch {
            let room = max_batch - running.len();
            1 + rng.gen_range(room.min(12))
        } else {
            0
        };
        for _ in 0..target_add {
            let Some(log_s) = free_logical.pop_front() else {
                break;
            };
            let seq_id = next_seq_id;
            next_seq_id += 1;
            let phys = mapper.acquire_or_reset(log_s);
            assert!(
                phys >= 0 && (phys as usize) < phys_usable,
                "round {round}: invalid phys {phys}"
            );
            if !prefix_saved_tag.is_empty() && rng.gen_range(4) == 0 {
                // Prefix-cache restore path
                let keys: Vec<i32> = prefix_saved_tag.keys().copied().collect();
                let pfx_log = keys[rng.gen_range(keys.len())];
                let pfx_phys = mapper.translate(pfx_log);
                assert!(
                    pfx_phys >= mapper.phys_prefix_start()
                        && (pfx_phys as usize) < mapper.phys_total()
                );
                assert_eq!(phys_mem_tag[pfx_phys as usize], prefix_saved_tag[&pfx_log]);
                phys_mem_tag[phys as usize] = seq_id;
            } else {
                phys_mem_tag[phys as usize] = seq_id;
            }
            running.push((seq_id, log_s, phys));
        }

        // Verify every live sequence still maps to its exact physical slot & intact memory tag.
        for &(seq_id, log_s, expected_phys) in &running {
            let got = mapper.translate(log_s);
            assert_eq!(
                got, expected_phys,
                "round {round}: seq {seq_id} logical {log_s} drifted"
            );
            assert_eq!(phys_mem_tag[got as usize], seq_id);
        }
        mapper.assert_invariants().unwrap();

        // 2. Periodically snapshot a live sequence into a prefix slot.
        if !running.is_empty() && rng.gen_range(5) == 0 {
            let idx = rng.gen_range(running.len());
            let (seq_id, log_s, _) = running[idx];
            let pfx_log = mapper.logical_prefix_start() + (rng.gen_range(prefix_slots) as i32);
            let src_p = mapper.translate(log_s);
            let dst_p = mapper.translate(pfx_log);
            phys_mem_tag[dst_p as usize] = phys_mem_tag[src_p as usize];
            prefix_saved_tag.insert(pfx_log, seq_id);
        }

        // 3. Choose between:
        //    (a) MTP/DFlash2 speculative verify round (when B <= 16 or every 3rd round)
        //    (b) Pure-decode step with random finishes & preemption
        //    (c) All-finished abandoned MTP wave (simulating commit_mtp.rs `any_alive == false`)
        let mode = rng.gen_range(10);
        if mode < 5 && !running.is_empty() && free_logical.len() >= running.len() * spec_k1 {
            // Speculative verify round: pop K+1 logical candidates per seq, pick winner, drop losers.
            let mut candidates: Vec<Vec<i32>> = Vec::with_capacity(running.len());
            for &(_, log_s, _) in &running {
                let mut cands = Vec::with_capacity(spec_k1);
                for _ in 0..spec_k1 {
                    let c = free_logical.pop_front().unwrap();
                    if c != log_s {
                        let _ = mapper.release_logical(c);
                    }
                    cands.push(c);
                }
                candidates.push(cands);
            }

            let all_finish_abandoned = mode == 0 && running.len() <= 16;
            if all_finish_abandoned {
                // Scheduler drops all sequences & returns all slots WITHOUT calling commit_verify_accept;
                // next wave triggers `release_all_active`!
                for (idx, (_, old_log, _)) in running.drain(..).enumerate() {
                    free_logical.push_back(old_log);
                    for &c in &candidates[idx] {
                        free_logical.push_back(c);
                    }
                }
                let _ = mapper.release_all_active();
                assert_eq!(mapper.active_phys_count(), 0);
                assert_eq!(mapper.free_phys_count(), phys_usable);
            } else {
                // Partial/full surviving commit_verify_accept
                let mut next_running = Vec::with_capacity(running.len());
                let mut surviving_logs = Vec::with_capacity(running.len());
                for (idx, (seq_id, old_log, expected_phys)) in running.drain(..).enumerate() {
                    let cands = &candidates[idx];
                    let surviving = rng.gen_range(4) != 0;
                    if surviving {
                        let j = rng.gen_range(spec_k1);
                        let winner = cands[j];
                        let (phys_s, _evicted) = mapper.transfer_verify_winner(old_log, winner);
                        assert_eq!(phys_s, expected_phys);
                        assert_eq!(phys_mem_tag[phys_s as usize], seq_id);
                        free_logical.push_back(old_log);
                        for (ci, &c) in cands.iter().enumerate() {
                            if ci != j {
                                free_logical.push_back(c);
                            }
                        }
                        surviving_logs.push(winner);
                        next_running.push((seq_id, winner, phys_s));
                    } else {
                        let _ = mapper.release_logical(old_log);
                        free_logical.push_back(old_log);
                        for &c in cands {
                            free_logical.push_back(c);
                        }
                    }
                }
                let _ = mapper.retain_live_logical(&surviving_logs);
                running = next_running;
                assert_eq!(mapper.active_phys_count(), running.len());
                assert_eq!(mapper.free_phys_count(), phys_usable - running.len());
            }
        } else {
            // Pure-decode step with random preemption & completions -> `retain_live_logical`.
            let drop_count = if running.is_empty() {
                0
            } else {
                rng.gen_range((running.len() / 2).max(1) + 1)
            };
            for _ in 0..drop_count {
                let idx = rng.gen_range(running.len());
                let (_, log_s, _) = running.swap_remove(idx);
                free_logical.push_back(log_s);
            }
            let live_logs: Vec<i32> = running.iter().map(|&(_, l, _)| l).collect();
            let _ = mapper.retain_live_logical(&live_logs);
            assert_eq!(mapper.active_phys_count(), running.len());
            assert_eq!(mapper.free_phys_count(), phys_usable - running.len());
        }

        // Exact zero-leak conservation check on EVERY single round!
        assert_eq!(
            mapper.active_phys_count() + mapper.free_phys_count(),
            phys_usable,
            "round {round}: physical slot count conservation violated"
        );
        mapper.assert_invariants().unwrap();
    }

    // Drain everything and confirm 100% of physical slots return to free pool.
    let _ = mapper.retain_live_logical(&[]);
    assert_eq!(mapper.active_phys_count(), 0);
    assert_eq!(mapper.free_phys_count(), phys_usable);
    mapper.assert_invariants().unwrap();
}

#[test]
fn non_decoupled_identity_mapper_and_eligibility_helpers() {
    let mut id_map = GdnSlotMapper::new(32, 0, 8);
    assert!(!id_map.is_decoupled());
    assert_eq!(id_map.phys_dummy(), 32);
    assert_eq!(id_map.translate(7), 7);
    assert_eq!(id_map.translate(32), 32);
    assert_eq!(id_map.translate(33), 33);
    let (p, ev) = id_map.transfer_verify_winner(3, 9);
    assert_eq!(p, 3);
    assert_eq!(ev, None);
    assert_eq!(id_map.translate(9), 3);
    assert_eq!(id_map.translate(3), 9);
    id_map.assert_invariants().unwrap();

    assert!(verify_replay_dims_eligible(30, 128, 128, 4, 8, 16, 5));
    assert!(!verify_replay_dims_eligible(0, 128, 128, 4, 8, 16, 5));
    assert!(!verify_replay_dims_eligible(30, 64, 128, 4, 8, 16, 5));
    // Stage 2 (wide verification): rounds wider than the old 8-token frontier are eligible
    // up to GDN_VERIFY_TMAX (= SPEC_VERIFY_K_CEIL + 1 = 16).
    assert!(verify_replay_dims_eligible(30, 128, 128, 4, 8, 16, 9));
    assert!(verify_replay_dims_eligible(30, 128, 128, 4, 8, 16, 16));
    assert!(!verify_replay_dims_eligible(30, 128, 128, 4, 8, 16, 17));
    assert_eq!(
        compute_prefix_gdn_slots(false, 30, 12288, 524288, 384 << 20),
        0
    );
    assert_eq!(
        compute_prefix_gdn_slots(true, 30, 12288, 524288, 384 << 20),
        25
    );
    assert_eq!(
        compute_prefix_gdn_slots(true, 30, 12288, 524288, 8 << 30),
        256
    );
}

#[test]
fn dynamic_prefix_gdn_slots_scales_for_32gb_v100_and_protects_16gb_kv() {
    let gib = 1024 * 1024 * 1024usize;
    let mib = 1024 * 1024usize;

    // Disabled or zero layers -> (0, 0)
    assert_eq!(
        compute_dynamic_prefix_gdn_slots(false, 30, 12288, 524288, 16 * gib, 32),
        (0, 0)
    );
    assert_eq!(
        compute_dynamic_prefix_gdn_slots(true, 0, 12288, 524288, 16 * gib, 32),
        (0, 0)
    );

    // Qwen4-35B TP4 (30 GDN layers, 15.35 MiB/slot) on 4x32GB V100 (~15 GiB free after base):
    // gets >= 64 slots (96 at C16, 192 at C32) while preserving >= 75% of free VRAM for KV!
    let free_35b = 15 * gib;
    let (slots_35b_c16, bytes_35b_c16) =
        compute_dynamic_prefix_gdn_slots(true, 30, 12288, 524288, free_35b, 16);
    assert!((64..=96).contains(&slots_35b_c16));
    assert!(free_35b - bytes_35b_c16 >= (free_35b * 3) / 4);
    assert_eq!(
        compute_prefix_gdn_slots(true, 30, 12288, 524288, bytes_35b_c16),
        slots_35b_c16
    );

    let (slots_35b_c32, bytes_35b_c32) =
        compute_dynamic_prefix_gdn_slots(true, 30, 12288, 524288, free_35b, 32);
    assert_eq!(slots_35b_c32, 192);
    assert!(free_35b - bytes_35b_c32 >= (free_35b * 3) / 4);

    // Qwen3.8-27B TP4 (48 GDN layers, 36.70 MiB/slot) on 4x32GB V100 (~16 GiB free after base):
    // gets >= 64 slots while preserving >= 75% of free VRAM for KV!
    let free_27b = 16 * gib;
    let conv_27b = 2560 * 3 * 2;
    let ssm_27b = 12 * 128 * 128 * 4;
    let (slots_27b, bytes_27b) =
        compute_dynamic_prefix_gdn_slots(true, 48, conv_27b, ssm_27b, free_27b, 16);
    assert!(slots_27b >= 64);
    assert!(free_27b - bytes_27b >= (free_27b * 3) / 4);
    assert_eq!(
        compute_prefix_gdn_slots(true, 48, conv_27b, ssm_27b, bytes_27b),
        slots_27b
    );

    // Tight 16GB GPU (27B TP2, 73.40 MiB/slot, only 1.2 GiB free after base):
    // scales down cleanly and ALWAYS preserves >= 75% of free VRAM for KV blocks!
    let free_tight = 1200 * mib;
    let conv_tp2 = 5120 * 3 * 2;
    let ssm_tp2 = 24 * 128 * 128 * 4;
    let (slots_tight, bytes_tight) =
        compute_dynamic_prefix_gdn_slots(true, 48, conv_tp2, ssm_tp2, free_tight, 16);
    assert!(slots_tight <= 4);
    assert!(free_tight - bytes_tight >= (free_tight * 3) / 4);
    assert_eq!(
        compute_prefix_gdn_slots(true, 48, conv_tp2, ssm_tp2, bytes_tight),
        slots_tight
    );

    // Extreme starvation (200 MiB free on 73.4 MiB/slot): drops to 0 rather than starving KV!
    let (slots_starved, bytes_starved) =
        compute_dynamic_prefix_gdn_slots(true, 48, conv_tp2, ssm_tp2, 200 * mib, 16);
    assert_eq!((slots_starved, bytes_starved), (0, 0));
}

#[test]
fn rsi_0073_promotes_c32_warm_prefix_slots_while_protecting_max_ctx_kv_floor() {
    let mib = 1024 * 1024usize;
    // Exact 16 GiB 35B NVFP4 TP4 GDN slot geometry (30 layers, 15.35 MiB/slot):
    // At C32 with ~2.38 GiB post-base free VRAM, 20% yields 31 slots (1 short of 32), while
    // promoting within the 25% KV cap safely reaches 34 slots (32 active + 2 checkpoint margin)
    // and keeps >= 75% VRAM AND > 262K max_context KV intact.
    let free_c32 = 2438 * mib;
    let fp16_ctx_floor = 1580 * mib;
    let (s32, b32) = compute_dynamic_prefix_gdn_slots_with_kv_floor(
        true,
        30,
        12288,
        524288,
        free_c32,
        32,
        fp16_ctx_floor,
    );
    assert!(s32 >= 32, "C32 must fit all 32 warm streams (got {s32})");
    assert!(free_c32 - b32 >= (free_c32 * 3) / 4);
    assert!(free_c32 - b32 >= fp16_ctx_floor);

    // At C64 FP16 (~1.92 GiB free, ~1.54 GiB needed for 262K FP16 KV): promotion MUST NOT breach
    // `min_kv_bytes`, keeping 25 slots safely so 262K max_context never fails boot.
    let free_c64 = 1966 * mib;
    let (s64_fp16, b64_fp16) = compute_dynamic_prefix_gdn_slots_with_kv_floor(
        true,
        30,
        12288,
        524288,
        free_c64,
        64,
        1580 * mib,
    );
    assert_eq!(s64_fp16, 25);
    assert!(free_c64 - b64_fp16 >= 1580 * mib);

    // At C64 INT8 (~0.83 GiB needed for 262K INT8 KV): safely lifts within 25% cap (25 -> 32)
    // while strictly retaining >= 75% of free VRAM for KV blocks.
    let (s64_int8, b64_int8) = compute_dynamic_prefix_gdn_slots_with_kv_floor(
        true,
        30,
        12288,
        524288,
        free_c64,
        64,
        850 * mib,
    );
    assert!((31..=32).contains(&s64_int8), "got {s64_int8}");
    assert!(free_c64 - b64_int8 >= (free_c64 * 3) / 4);
}

#[test]
fn committed_verify_round_with_clear_after_preserves_live_gdn_slots() {
    // Decoupled pool: 120 logical slots backed by 20 physical GPU slots (+1 dummy +4 prefix).
    let mut mapper = GdnSlotMapper::new(120, 20, 4);
    let mut tracker = GdnReplayTracker::new(true, mapper.phys_total(), 16, 5);

    // Admit two live sequences and record their assigned physical slots.
    let phys_a = mapper.acquire_or_reset(0);
    let phys_b = mapper.acquire_or_reset(1);
    assert!(phys_a >= 0 && phys_b >= 0 && phys_a != phys_b);

    // Run a K+1 = 5 verify round for both sequences.
    tracker.begin_verify_round(5);
    let out_a = [10, 11, 12, 13, 14];
    let out_b = [20, 21, 22, 23, 24];
    let (pa, rlen_a, rmap_a) = tracker.prepare_verify_seq(&mut mapper, 0, 0, &out_a, true);
    let (pb, rlen_b, rmap_b) = tracker.prepare_verify_seq(&mut mapper, 1, 1, &out_b, true);
    assert_eq!((pa, rlen_a, rmap_a), (phys_a, 0, 0));
    assert_eq!((pb, rlen_b, rmap_b), (phys_b, 0, 2));
    assert!(tracker.has_uncommitted_round());

    // Commit verify acceptance with `clear_after = true` (P0-2 fix for qwen35_dense):
    // seq 0 accepts j=2 (winner logical slot 12), seq 1 accepts j=4 (winner logical slot 24).
    tracker.commit_verify_accept(&mut mapper, &[2, 4], &[0, 1], 2, true);
    assert!(
        !tracker.has_uncommitted_round(),
        "committed verify round must clear last_round_state_slots"
    );
    assert_eq!(mapper.translate(12), phys_a);
    assert_eq!(mapper.translate(24), phys_b);
    assert_eq!(mapper.active_phys_count(), 2);

    // Next standard step (prefill/decode): the tracker MUST NOT falsely reclaim the
    // committed sequences or wipe their deferred replay lengths.
    assert!(!tracker.reclaim_abandoned_verify_round(&mut mapper));
    assert_eq!(mapper.translate(12), phys_a);
    assert_eq!(mapper.translate(24), phys_b);
    assert_eq!(mapper.active_phys_count(), 2);

    let pending = tracker.take_pending_replays(&mapper, &[12, 24]);
    assert_eq!(pending.len(), 2);
    assert_eq!(pending[0].0, phys_a);
    assert_eq!(pending[0].1, 3); // j=2 -> 3 tokens
    assert_eq!(pending[1].0, phys_b);
    assert_eq!(pending[1].1, 5); // j=4 -> 5 tokens
    mapper.assert_invariants().unwrap();

    // Contrast: an abandoned round (where `commit_verify_accept` is skipped because all seqs
    // finished) MUST still be reclaimed on the next step.
    tracker.begin_verify_round(5);
    let _ = tracker.prepare_verify_seq(&mut mapper, 12, 0, &[30, 31, 32, 33, 34], true);
    let _ = tracker.prepare_verify_seq(&mut mapper, 24, 1, &[40, 41, 42, 43, 44], true);
    assert!(tracker.has_uncommitted_round());
    assert!(tracker.reclaim_abandoned_verify_round(&mut mapper));
    assert!(!tracker.has_uncommitted_round());
    assert_eq!(mapper.active_phys_count(), 0);
    assert_eq!(mapper.free_phys_count(), 20);
    mapper.assert_invariants().unwrap();
}

#[test]
fn subset_verify_never_reclaims_a_parked_request_or_its_replay() {
    let mut mapper = GdnSlotMapper::new(64, 8, 2);
    let mut tracker = GdnReplayTracker::new(true, mapper.phys_total(), 4, 5);
    let parked = mapper.acquire_or_reset(0);
    let active = mapper.acquire_or_reset(1);
    tracker.begin_verify_round(5);
    tracker.prepare_verify_seq(&mut mapper, 0, 0, &[10, 11, 12, 13, 14], true);
    tracker.commit_verify_accept(&mut mapper, &[2], &[0], 1, true);
    assert_eq!(mapper.translate(1), active);
    tracker.begin_verify_round(5);
    tracker.prepare_verify_seq(&mut mapper, 1, 1, &[20, 21, 22, 23, 24], true);
    tracker.commit_verify_accept(&mut mapper, &[0], &[1], 1, true);
    assert_eq!(mapper.translate(12), parked);
    tracker.begin_verify_round(5);
    tracker.prepare_verify_seq(&mut mapper, 20, 1, &[30, 31, 32, 33, 34], true);
    assert!(tracker.reclaim_abandoned_verify_round(&mut mapper));
    assert_eq!(mapper.translate(20), -1);
    assert_eq!(mapper.translate(12), parked);
    assert_eq!(tracker.take_pending_replays(&mapper, &[12])[0].1, 3);
    mapper.assert_invariants().unwrap();
}

#[test]
fn hybrid_gdn_pool_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<super::HybridGdnPool>();
    assert_send_sync::<super::GdnReplayState>();
    assert_send_sync::<super::GdnLayerStorage>();
}
