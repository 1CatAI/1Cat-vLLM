// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for RSI-0040: Multi-Scale Pool-Bounded Hybrid GDN Checkpointing
// (128K mid-prompt edit reuse, multi-doc rotation, short-prompt zero overhead, tight-pool safety).

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use onecat_plan::{PrefillLanePlan, PrefillLaneTier};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::prefix::{DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS, plan_multiscale_boundaries};
use super::{ContinuousScheduler, ScheduledWork};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

const GIB: u64 = 1024 * 1024 * 1024;
const ACTIVE_GDN_SLOTS: usize = 16;
const PREFIX_GDN_START: i32 = 16;

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn make_req(
    id: u64,
    prompt: Vec<i32>,
) -> (
    GenerateRequest,
    CancellationToken,
    mpsc::UnboundedReceiver<TokenOutput>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    let cancel = CancellationToken::new();
    (
        GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: prompt,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 1,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority: 0,
            cancel: cancel.clone(),
            tx,
        },
        cancel,
        rx,
    )
}

fn lane_plan() -> PrefillLanePlan {
    PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, true, 8, true)
}

fn make_doc(seed: usize, len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| (((i.wrapping_mul(31) ^ seed.wrapping_mul(997)) % 59) + 1) as i32)
        .collect()
}

fn edit_doc_at(base: &[i32], edit_pos: usize, salt: i32) -> Vec<i32> {
    let mut out = base.to_vec();
    for (idx, tok) in out[edit_pos..].iter_mut().enumerate() {
        *tok = ((*tok + salt + (idx as i32 % 13)) % 59) + 1;
    }
    out
}

#[derive(Debug, Default)]
struct HybridRunReport {
    cached_tokens: usize,
    lane_chunks: usize,
    main_steps: usize,
    min_lane_chunk: usize,
    saves: usize,
    restores: usize,
    restore_slots: Vec<i32>,
    save_slots: Vec<i32>,
}

/// Runs one hybrid request to completion (`max_tokens = 1`) through either Prefill Lane + Main
/// Path handoff (`use_lane = true`) or pure Main Path (`use_lane = false`).
fn run_hybrid_req(
    sched: &mut ContinuousScheduler,
    req_id: u64,
    prompt: Vec<i32>,
    use_lane: bool,
    tok: &Tokenizer,
) -> HybridRunReport {
    let (req, _cancel, mut rx) = make_req(req_id, prompt);
    sched.enqueue(req);

    let mut report = HybridRunReport {
        min_lane_chunk: usize::MAX,
        ..HybridRunReport::default()
    };

    if use_lane {
        let _ = sched.try_admit_to_lane();
        while let Some(task) = sched.next_lane_chunk(PrefillLaneTier::Full) {
            report.lane_chunks += 1;
            report.min_lane_chunk = report
                .min_lane_chunk
                .min(task.input.step.num_tokens as usize);
            for &(src_prefix, dst_active) in &task.input.restore_gdn_copies {
                assert!(
                    dst_active >= 0 && (dst_active as usize) < ACTIVE_GDN_SLOTS,
                    "restore target must be an active GDN slot"
                );
                report.restores += 1;
                report.restore_slots.push(src_prefix);
            }
            for &(src_active, dst_prefix) in &task.input.save_gdn_copies {
                assert!(
                    src_active >= 0 && (src_active as usize) < ACTIVE_GDN_SLOTS,
                    "save source must be an active GDN slot"
                );
                report.saves += 1;
                report.save_slots.push(dst_prefix);
            }
            let _ = sched.complete_lane_chunk(task.req_id, task.next_computed_tokens);
        }
    }

    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        report.main_steps += 1;
        for &(src_prefix, dst_active) in &step.restore_gdn_copies {
            assert!(dst_active >= 0 && (dst_active as usize) < ACTIVE_GDN_SLOTS);
            report.restores += 1;
            report.restore_slots.push(src_prefix);
        }
        for &(src_active, dst_prefix) in &step.save_gdn_copies {
            assert!(src_active >= 0 && (src_active as usize) < ACTIVE_GDN_SLOTS);
            report.saves += 1;
            report.save_slots.push(dst_prefix);
        }
        let sampled = vec![7i32; step.seqs.len()];
        sched.commit_step(&step, &sampled, tok);
    }

    while let Ok(out) = rx.try_recv() {
        report.cached_tokens = out.cached_tokens;
    }
    report
}

fn new_hybrid_sched(
    kv_blocks: usize,
    max_concurrency: usize,
    prefix_gdn_slots: usize,
    use_lane: bool,
) -> ContinuousScheduler {
    let kv = PagedKvPool::new(kv_blocks, 16, true);
    let mut sched = ContinuousScheduler::new(
        kv,
        ACTIVE_GDN_SLOTS,
        max_concurrency,
        4096,
        262_144,
        true,
        0,
        0,
        vec![63],
    )
    .with_hybrid_prefix_cache(PREFIX_GDN_START, prefix_gdn_slots)
    .with_sparse_checkpoint_policy(
        SparseCheckpointPolicy::sparse_default()
            .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
    );
    if use_lane {
        sched = sched.with_prefill_lane(lane_plan());
    }
    sched
}

#[test]
fn rsi0040_128k_prefill_lane_and_main_path_mid_edit_hits_without_self_eviction() {
    let tok = dummy_tokenizer();
    let doc_128k = make_doc(1, 131_072);

    // 1. Prefill Lane (27B/35B 64-slot GDN pool, max_concurrency=4 -> 16 slots/prompt;
    //    40k KV blocks match real 4x32GB V100 capacity so all 7 sequential edit branches stay resident).
    let mut sched_lane = new_hybrid_sched(40_000, 4, 64, true);
    let cold = run_hybrid_req(&mut sched_lane, 1, doc_128k.clone(), true, &tok);
    assert_eq!(cold.cached_tokens, 0);
    assert_eq!(
        cold.saves, 16,
        "128K prompt must fit cleanly in 16 slots (zero self-eviction)"
    );
    assert_eq!(sched_lane.hybrid_cache.as_ref().unwrap().len(), 16);
    assert_eq!(
        sched_lane.hybrid_cache.as_ref().unwrap().free_gdn_slots(),
        48
    );
    assert!(
        cold.save_slots
            .iter()
            .all(|&s| (PREFIX_GDN_START..PREFIX_GDN_START + 64).contains(&s)),
        "checkpoint saves must exclusively use dedicated prefix_gdn_slots"
    );
    assert!(
        cold.min_lane_chunk >= 129,
        "Mini-PD chunking must never emit < 129-token chunks (got {})",
        cold.min_lane_chunk
    );
    assert_eq!(
        cold.lane_chunks, 64,
        "8K checkpoint grid must preserve full 2048-token lane chunks (no 512-token chopping)"
    );

    // Exact RSI-0040 mid-prompt edits (64,917 and 64,942 common tokens) + 25%/75%/95%/tail/exact.
    let cases = [
        (2u64, edit_doc_at(&doc_128k, 64_917, 3), 57_344usize),
        // After req 2 commits its RadixCache/GDN fork checkpoint at 64,912 (`floor(64917/16)*16`),
        // a second nearby mid-edit at 64,942 reuses all 64,912 shared tokens directly!
        (3u64, edit_doc_at(&doc_128k, 64_942, 5), 64_912usize),
        (4u64, edit_doc_at(&doc_128k, 32_800, 7), 32_768usize),
        (5u64, edit_doc_at(&doc_128k, 98_400, 11), 98_304usize),
        (6u64, edit_doc_at(&doc_128k, 124_348, 13), 122_880usize),
        (7u64, edit_doc_at(&doc_128k, 131_060, 17), 131_056usize),
        (8u64, doc_128k.clone(), 131_056usize),
    ];
    for (req_id, prompt, expected_hit) in cases {
        let rep = run_hybrid_req(&mut sched_lane, req_id, prompt, true, &tok);
        assert_eq!(
            rep.cached_tokens, expected_hit,
            "lane edit case req_id={req_id} must reuse safe GDN + RadixCache checkpoint"
        );
        assert_eq!(rep.restores, 1, "req_id={req_id} must restore 1 GDN state");
        assert!(
            rep.restore_slots
                .iter()
                .all(|&s| (PREFIX_GDN_START..PREFIX_GDN_START + 64).contains(&s))
        );
        if rep.lane_chunks > 0 {
            assert!(
                rep.min_lane_chunk >= 129,
                "req_id={req_id} violated >= 129 lane chunk invariant: {}",
                rep.min_lane_chunk
            );
        }
    }

    // 2. Main Path (`prefill_chunk = 4096`, no Prefill Lane) must achieve identical 128K reuse.
    let mut sched_main = new_hybrid_sched(24_000, 4, 64, false);
    let cold_main = run_hybrid_req(&mut sched_main, 10, doc_128k.clone(), false, &tok);
    assert_eq!(cold_main.cached_tokens, 0);
    assert_eq!(cold_main.saves, 16);
    assert_eq!(
        cold_main.main_steps, 33,
        "Main Path 4096-token chunks must not be chopped by 8K checkpoint grid"
    );
    let mid_main = run_hybrid_req(
        &mut sched_main,
        11,
        edit_doc_at(&doc_128k, 64_917, 19),
        false,
        &tok,
    );
    assert_eq!(mid_main.cached_tokens, 57_344);
    assert_eq!(mid_main.restores, 1);
    let tail_main = run_hybrid_req(
        &mut sched_main,
        12,
        edit_doc_at(&doc_128k, 131_060, 23),
        false,
        &tok,
    );
    assert_eq!(tail_main.cached_tokens, 131_056);
    assert_eq!(tail_main.restores, 1);
}

#[test]
fn rsi0040_four_128k_docs_coexist_and_ancestor_lru_keeps_hot_doc_midpoints_warm() {
    let tok = dummy_tokenizer();
    // 45,000 KV blocks holds 5 x 128K docs (40,960 blocks) so GDN 64-slot LRU governs eviction.
    let mut sched = new_hybrid_sched(45_000, 4, 64, true);
    let docs: Vec<Vec<i32>> = (1..=5).map(|s| make_doc(s, 131_072)).collect();

    // Load 4 distinct 128K documents: 4 * 16 = 64 GDN slots (exact full pool, zero evictions).
    for (i, doc) in docs[..4].iter().enumerate() {
        let rep = run_hybrid_req(&mut sched, (i + 1) as u64, doc.clone(), true, &tok);
        assert_eq!(rep.cached_tokens, 0);
        assert_eq!(rep.saves, 16);
    }
    assert_eq!(sched.hybrid_cache.as_ref().unwrap().len(), 64);
    assert_eq!(sched.hybrid_cache.as_ref().unwrap().free_gdn_slots(), 0);

    // Returning to Doc 1 gets full replay hit AND refreshes all 15 interior ancestor checkpoints.
    let hit_doc1 = run_hybrid_req(&mut sched, 10, docs[0].clone(), true, &tok);
    assert_eq!(hit_doc1.cached_tokens, 131_056);

    // Insert 5th 128K document: evicts oldest 16 slots (Doc 2), preserving refreshed Doc 1!
    let doc5 = run_hybrid_req(&mut sched, 11, docs[4].clone(), true, &tok);
    assert_eq!(doc5.cached_tokens, 0);
    assert_eq!(sched.hybrid_cache.as_ref().unwrap().len(), 64);

    // Doc 1 mid-edit at 64,917 MUST still hit 57,344 (interior checkpoints survived Doc 5!).
    let doc1_mid = run_hybrid_req(&mut sched, 12, edit_doc_at(&docs[0], 64_917, 7), true, &tok);
    assert_eq!(doc1_mid.cached_tokens, 57_344);
}

#[test]
fn rsi0040_short_prompts_add_zero_extra_periodic_slots_and_zero_interval_stays_exact() {
    let tok = dummy_tokenizer();
    let mut sched = new_hybrid_sched(4096, 4, 64, false);

    for (idx, &len) in [512usize, 2048, 4096, 8192].iter().enumerate() {
        let doc = make_doc(100 + idx, len);
        let rep = run_hybrid_req(&mut sched, (idx + 1) as u64, doc, false, &tok);
        assert_eq!(rep.cached_tokens, 0);
        assert_eq!(
            rep.saves, 1,
            "short prompt len={len} must only save its single replay boundary (0 extra periodic slots)"
        );
    }
    assert_eq!(sched.hybrid_cache.as_ref().unwrap().len(), 4);

    // Explicit `retention_interval_tokens == 0` retains exact sparse split+replay behavior.
    let zero_policy = SparseCheckpointPolicy::sparse_default();
    assert_eq!(
        plan_multiscale_boundaries(131_072, 16, 0, &[32_768], zero_policy, 64, 8),
        vec![32_768, 131_056]
    );
}

#[test]
fn rsi0040_tight_pool_eviction_pinning_and_abort_cleanup_never_leak_or_panic() {
    let tok = dummy_tokenizer();
    let cap = 4usize;
    let mut sched = new_hybrid_sched(16_384, 4, cap, true);

    // 1. Pool exhaustion under 4 distinct 32K prompts on cap=4 preserves all 4 endpoints
    //    (evicting earlier periodic snapshots first, never leaking or panicking).
    let mut first_doc = Vec::new();
    for i in 1..=4u64 {
        let doc = make_doc(200 + i as usize, 32_768);
        if i == 1 {
            first_doc = doc.clone();
        }
        let rep = run_hybrid_req(&mut sched, i, doc, true, &tok);
        assert_eq!(rep.cached_tokens, 0);
        assert!(rep.saves <= 4, "cap=4 must bound each prompt to <= 4 slots");
    }
    {
        let hc = sched.hybrid_cache.as_ref().unwrap();
        assert_eq!(hc.len() + hc.free_gdn_slots(), cap);
        assert_eq!(hc.endpoint_count(), 4);
        assert_eq!(hc.periodic_count(), 0);
    }
    let rep_first = run_hybrid_req(&mut sched, 5, first_doc, false, &tok);
    assert_eq!(
        rep_first.cached_tokens, 32_752,
        "endpoint-first priority must retain doc1 replay endpoint when 4 docs fit in cap=4"
    );

    // 2. Main Path mid-chunk abort (`commit_aborted_step`): with 2 docs on cap=4, surplus slots
    //    retain `base_doc`'s 16K midpoint so abort exercises unpinning + pending GDN recycle!
    let mut sched = new_hybrid_sched(16_384, 4, cap, true);
    let _ = run_hybrid_req(&mut sched, 1, make_doc(210, 32_768), true, &tok);
    let base_doc = make_doc(211, 32_768);
    let rep_base = run_hybrid_req(&mut sched, 2, base_doc.clone(), true, &tok);
    assert_eq!(rep_base.cached_tokens, 0);
    assert_eq!(rep_base.saves, 2);
    let edit_a = edit_doc_at(&base_doc, 20_000, 3);
    let (req_main, _cancel_m, _rx_m) = make_req(10, edit_a);
    sched.enqueue(req_main);
    let ScheduledWork::Standard(step1) = sched.schedule_next().unwrap() else {
        panic!("expected main path step");
    };
    assert_eq!(step1.restore_gdn_copies.len(), 1);
    assert_eq!(step1.pinned_restore_hashes.len(), 1);
    let pin_hash = step1.pinned_restore_hashes[0];
    assert_eq!(
        sched
            .hybrid_cache
            .as_ref()
            .unwrap()
            .get(pin_hash)
            .unwrap()
            .ref_count,
        1
    );
    let aborted = sched.commit_aborted_step(&step1);
    assert_eq!(aborted, vec![10]);
    assert_eq!(
        sched
            .hybrid_cache
            .as_ref()
            .unwrap()
            .get(pin_hash)
            .unwrap()
            .ref_count,
        0
    );
    assert_eq!(sched.free_gdn_slots.len(), ACTIVE_GDN_SLOTS);
    assert_eq!(
        sched.hybrid_cache.as_ref().unwrap().len()
            + sched.hybrid_cache.as_ref().unwrap().free_gdn_slots(),
        cap
    );

    // 3. Prefill Lane cancel mid-chunk (a) on a restore chunk (unpins restore hash) and (b) on a
    //    checkpoint-save chunk (recycles allocated dst_prefix_slot), with zero slot or KV leaks.
    let edit_b = edit_doc_at(&base_doc, 20_000, 9);
    let (req_lane, cancel_l, _rx_l) = make_req(11, edit_b);
    sched.enqueue(req_lane);
    assert_eq!(sched.try_admit_to_lane(), 1);
    let task = sched.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    assert_eq!(task.input.restore_gdn_copies.len(), 1);
    cancel_l.cancel();
    assert!(!sched.complete_lane_chunk(task.req_id, task.next_computed_tokens));
    assert_eq!(sched.lane_active_jobs(), 0);
    assert_eq!(sched.kv_pool.block_table(11), None);

    let edit_c = edit_doc_at(&base_doc, 20_000, 15);
    let (req_save_cancel, cancel_sc, _rx_sc) = make_req(12, edit_c);
    sched.enqueue(req_save_cancel);
    assert_eq!(sched.try_admit_to_lane(), 1);
    let mut cancelled_on_save = false;
    while let Some(task) = sched.next_lane_chunk(PrefillLaneTier::Full) {
        if !task.input.save_gdn_copies.is_empty() {
            cancel_sc.cancel();
            assert!(!sched.complete_lane_chunk(task.req_id, task.next_computed_tokens));
            cancelled_on_save = true;
            break;
        }
        assert!(!sched.complete_lane_chunk(task.req_id, task.next_computed_tokens));
    }
    assert!(
        cancelled_on_save,
        "expected final lane chunk to plan a GDN checkpoint save"
    );
    assert_eq!(sched.lane_active_jobs(), 0);
    assert_eq!(sched.free_gdn_slots.len(), ACTIVE_GDN_SLOTS);
    let hc = sched.hybrid_cache.as_ref().unwrap();
    assert_eq!(hc.len() + hc.free_gdn_slots(), cap);
    assert_eq!(sched.kv_pool.used_blocks(), 0);
    assert_eq!(sched.kv_pool.block_table(12), None);
}

#[test]
fn rsi0040_multiscale_boundaries_respect_scaling_and_min_lane_chunk_129() {
    let policy = SparseCheckpointPolicy::sparse_default()
        .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS);

    // Production 27B/35B config (`cap=64, max_concurrency=8`): 8 slots/doc -> 16K stride on 128K
    // (64,917 mid-edit hits 49,152) and 32K stride on 256K (131,072 mid-edit hits 131,072).
    let b128_c8 = plan_multiscale_boundaries(131_072, 16, 0, &[], policy, 64, 8);
    assert_eq!(b128_c8.len(), 8);
    assert!(b128_c8.contains(&49_152));
    assert_eq!(*b128_c8.last().unwrap(), 131_056);

    let b256_c8 = plan_multiscale_boundaries(262_144, 16, 0, &[], policy, 64, 8);
    assert_eq!(b256_c8.len(), 8);
    assert!(b256_c8.contains(&131_072));
    assert_eq!(*b256_c8.last().unwrap(), 262_128);

    // Tight VRAM (`cap=16, max_concurrency=8`): 2 slots/doc -> midpoint 65,536 + replay 131,056.
    let b128_tight = plan_multiscale_boundaries(131_072, 16, 0, &[], policy, 16, 8);
    assert_eq!(b128_tight, vec![65_536, 131_056]);

    // Exhaustive invariant sweep near 8K multiples (guards against < 129-token Mini-PD tails).
    for &prompt_len in &[16_384usize, 16_400, 16_440, 16_512, 16_640, 131_120] {
        for &cap in &[2usize, 4, 16, 64, 96] {
            for &conc in &[1usize, 4, 8, 16, 64] {
                let replay = ((prompt_len - 1) / 16) * 16;
                let targets = plan_multiscale_boundaries(prompt_len, 16, 0, &[], policy, cap, conc);
                assert!(targets.len() <= cap.max(1));
                assert!(targets.windows(2).all(|w| w[0] < w[1]));
                for &t in &targets {
                    assert!(t > 0 && t <= replay && t.is_multiple_of(16));
                    if t < replay {
                        assert!(
                            replay - t >= 256,
                            "periodic target {t} too close to replay {replay} (len={prompt_len})"
                        );
                    }
                }
            }
        }
    }

    // End-to-end lane chunking near 8K multiples must keep every chunk >= 129 tokens (`RSI-0020`).
    let tok = dummy_tokenizer();
    let mut sched = new_hybrid_sched(16_384, 4, 64, true);
    for (idx, &len) in [16_400usize, 16_440, 16_512, 131_120].iter().enumerate() {
        let doc = make_doc(300 + idx, len);
        let rep = run_hybrid_req(&mut sched, (idx + 1) as u64, doc, true, &tok);
        assert!(
            rep.min_lane_chunk >= 129,
            "prompt len={len} produced sub-129 lane chunk: {}",
            rep.min_lane_chunk
        );
    }
}

#[test]
fn rsi0076_sixteen_sessions_in_seventeen_gdn_slots_retain_full_replay_and_single_doc_edit() {
    let tok = dummy_tokenizer();
    // Exact RSI-0076 Flash-Next topology: 17 prefix GDN slots, max_concurrency=16,
    // 16 distinct 24,577-token sessions sharing only block 0 (16-token template prefix).
    let mut sched = new_hybrid_sched(30_261, 16, 17, false);
    let shared_block0: Vec<i32> = (1..=16).collect();
    let make_session = |seed: usize| -> Vec<i32> {
        let mut p = shared_block0.clone();
        p.extend(make_doc(seed, 24_577 - 16));
        p
    };

    let group1: Vec<Vec<i32>> = (1..=16).map(|i| make_session(100 + i)).collect();
    let mut next_id = 1u64;

    // 1. Sequential warmup of all 16 sessions (max_tokens=1).
    for doc in &group1 {
        let _ = run_hybrid_req(&mut sched, next_id, doc.clone(), false, &tok);
        next_id += 1;
    }
    let hc = sched.hybrid_cache.as_ref().unwrap();
    // 1-block shared template header (16 tokens) no longer steals a GDN endpoint slot,
    // leaving 16 endpoints + 1 spare slot for a real periodic midpoint checkpoint!
    assert_eq!(hc.endpoint_count(), 16);
    assert_eq!(hc.periodic_count(), 1);

    // 2. ABBA replay waves: C8, C16, C16, C8 -> EVERY single request MUST hit full 24,576!
    for wave in [0..8, 0..16, 0..16, 0..8] {
        for idx in wave {
            let rep = run_hybrid_req(&mut sched, next_id, group1[idx].clone(), false, &tok);
            next_id += 1;
            assert_eq!(
                rep.cached_tokens,
                24_576,
                "RSI-0076 regression: group1 session {} missed full replay (got {})",
                idx + 1,
                rep.cached_tokens
            );
        }
    }

    // 3. Second group of 16 distinct 24,577-token sessions sharing block 0 (continuation set):
    //    warm up all 16 -> evicts group1 endpoints cleanly while keeping shared block 0 + all 16 group2 endpoints.
    let group2: Vec<Vec<i32>> = (1..=16).map(|i| make_session(500 + i)).collect();
    for doc in &group2 {
        let _ = run_hybrid_req(&mut sched, next_id, doc.clone(), false, &tok);
        next_id += 1;
    }
    for wave in [0..8, 0..16, 0..16, 0..8] {
        for idx in wave {
            let rep = run_hybrid_req(&mut sched, next_id, group2[idx].clone(), false, &tok);
            next_id += 1;
            assert_eq!(
                rep.cached_tokens,
                24_576,
                "RSI-0076 regression: group2 session {} missed full replay (got {})",
                idx + 1,
                rep.cached_tokens
            );
        }
    }

    // 4. Verify single-doc mid-prompt edit (`RSI-0040`) STILL retains periodic checkpoints on the
    //    exact same `max_concurrency=16, prefix_gdn_slots=17` configuration when lightly loaded.
    let mut single_sched = new_hybrid_sched(30_261, 16, 17, false);
    let long_doc = make_doc(900, 65_536);
    let _ = run_hybrid_req(&mut single_sched, 1, long_doc.clone(), false, &tok);
    let edited = edit_doc_at(&long_doc, 40_000, 7);
    let edit_rep = run_hybrid_req(&mut single_sched, 2, edited, false, &tok);
    assert!(
        edit_rep.cached_tokens >= 32_768,
        "RSI-0040 regression on C16/17-slot server: mid-edit hit only {} tokens",
        edit_rep.cached_tokens
    );
}

#[test]
fn rsi0060_and_rsi0012_suppress_single_block_split_stub_and_dangling_hybrid_kv_blocks() {
    let tok = dummy_tokenizer();

    // 1. RSI-0060: prime(1024, max_tokens=32) saves replay GDN at 1008 (63 blocks).
    //    Neither post-replay tail block 63 (1008..1024) nor decoded blocks (1024..1056) may
    //    linger in RadixCache without a GDN checkpoint; warm(1077) must run [1008..1072) as ONE
    //    M=64 chunk and retain its own fresh physical block 63 across chunk 1 -> chunk 2.
    let mut sched = new_hybrid_sched(2048, 1, 16, false);
    let full_1077 = make_doc(60, 1077);
    let (mut r_prime, _cp, _rxp) = make_req(1, full_1077[..1024].to_vec());
    r_prime.sampling.max_tokens = 32;
    sched.enqueue(r_prime);
    while sched.has_work() {
        let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
            break;
        };
        sched.commit_step(&step, &[42], &tok);
    }
    assert_eq!(sched.hybrid_cache.as_ref().unwrap().endpoint_count(), 1);
    assert_eq!(
        sched.radix_digest(128).len(),
        63,
        "only checkpointed blocks [0..63) (0..1008) may reside in hybrid RadixCache"
    );

    let (r_warm, _c_warm, _rx) = make_req(2, full_1077.clone());
    sched.enqueue(r_warm);
    let mut warm_chunks = Vec::new();
    let mut warm_saves = 0usize;
    let mut warm_blk63_before_commit = None;
    let mut warm_blk63_after_commit = None;
    loop {
        let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
            break;
        };
        warm_chunks.push(step.input.num_tokens);
        warm_saves += step.save_gdn_copies.len();
        if warm_chunks.len() == 1 {
            warm_blk63_before_commit = sched
                .kv_pool
                .block_table(2)
                .and_then(|bt| bt.get(63).copied());
        }
        sched.commit_step(&step, &[42], &tok);
        if warm_chunks.len() == 1 {
            warm_blk63_after_commit = sched
                .kv_pool
                .block_table(2)
                .and_then(|bt| bt.get(63).copied());
        }
        if sched.running.is_empty() && sched.waiting.is_empty() {
            break;
        }
    }
    assert_eq!(
        warm_chunks,
        vec![64, 5],
        "warm must not chop 1008..1072 into 16+48"
    );
    assert_eq!(
        warm_saves, 1,
        "must save only replay(1072), not 1-block stub(1024)"
    );
    assert!(warm_blk63_before_commit.is_some());
    assert_eq!(
        warm_blk63_before_commit, warm_blk63_after_commit,
        "fresh M=64 block 63 must be adopted, not replaced by a dangling M=16 block"
    );
    assert_eq!(sched.radix_digest(128).len(), 67);
    let rep = run_hybrid_req(&mut sched, 3, full_1077, false, &tok);
    assert_eq!(rep.cached_tokens, 1072);

    // 2. RSI-0012: prime(16) saves 0 GDN checkpoints and must leave 0 dangling KV blocks in
    //    RadixCache so target(54) (cached=0) runs identically to cold with zero block swapping.
    let mut sched12 = new_hybrid_sched(256, 1, 8, false);
    let full_54 = make_doc(12, 54);
    let _ = run_hybrid_req(&mut sched12, 1, full_54[..16].to_vec(), false, &tok);
    assert!(
        sched12.radix_digest(16).is_empty(),
        "prime(16) has 0 GDN checkpoints and must not insert dangling block 0 into RadixCache"
    );
    assert_eq!(sched12.kv_blocks_free(), 256);

    let (r_54, _c54, _rx54) = make_req(2, full_54);
    sched12.enqueue(r_54);
    let mut chunks54 = Vec::new();
    let mut blk0_before = None;
    let mut blk0_after = None;
    loop {
        let Some(ScheduledWork::Standard(step)) = sched12.schedule_next() else {
            break;
        };
        chunks54.push(step.input.num_tokens);
        if chunks54.len() == 1 {
            blk0_before = sched12
                .kv_pool
                .block_table(2)
                .and_then(|bt| bt.first().copied());
        }
        sched12.commit_step(&step, &[42], &tok);
        if chunks54.len() == 1 {
            blk0_after = sched12
                .kv_pool
                .block_table(2)
                .and_then(|bt| bt.first().copied());
        }
        if sched12.running.is_empty() && sched12.waiting.is_empty() {
            break;
        }
    }
    assert_eq!(
        chunks54,
        vec![48, 6],
        "target(54) must run [0..48), [48..54) identical to cold"
    );
    assert_eq!(blk0_before, blk0_after);

    // 3. Cancelling a hybrid prefill chunk before reaching a GDN checkpoint leaves 0 dangling blocks.
    //    (new_hybrid_sched uses prefill_chunk = 4096; a 6144-token doc has replay = 6128, so
    //    chunk 1 = [0..4096) has no GDN checkpoint and must leave RadixCache completely empty.)
    let mut sched_cancel = new_hybrid_sched(512, 1, 8, false);
    let (r_long, c_long, _rx_long) = make_req(10, make_doc(99, 6144));
    sched_cancel.enqueue(r_long);
    let ScheduledWork::Standard(chunk1) = sched_cancel.schedule_next().unwrap() else {
        panic!("expected chunk 1");
    };
    assert_eq!(chunk1.input.num_tokens, 4096);
    assert!(chunk1.save_gdn_copies.is_empty());
    c_long.cancel();
    sched_cancel.commit_step(&chunk1, &[0], &tok);
    assert!(
        sched_cancel.radix_digest(128).is_empty(),
        "uncheckpointed cancelled chunk must leave 0 dangling blocks in hybrid RadixCache"
    );
    assert_eq!(sched_cancel.kv_blocks_free(), 512);
}

#[test]
fn sglang_paused_long_session_survives_fast_multi_turn_agent_churn_on_64_slot_pool() {
    let tok = dummy_tokenizer();
    // Reproduces the exact ai1 production failure mode on a 64-slot pool:
    // - 1 shared system prompt (1,936 tokens = 121 blocks)
    // - 1 paused 131K long session (Session L)
    // - 2 fast multi-turn Agents (A and B) running 40 turns each (80 total turns > 64 slots!)
    // Before SGLang level=2 superseded-parent demotion + state_cost + Periodic reserve,
    // Agents A & B thrashed all 64 slots in 32 turns each, evicting Session L down to 1,936 or 0!
    let mut sched = new_hybrid_sched(40_000, 32, 64, false);
    let sys_prompt = make_doc(777, 1_936);

    let mut session_l = sys_prompt.clone();
    session_l.extend(make_doc(801, 131_072 - 1_936));
    let cold_l = run_hybrid_req(&mut sched, 1, session_l.clone(), false, &tok);
    assert_eq!(cold_l.cached_tokens, 0);

    let mut agent_a = sys_prompt.clone();
    agent_a.extend(make_doc(802, 16_000 - 1_936));
    let mut agent_b = sys_prompt.clone();
    agent_b.extend(make_doc(803, 16_000 - 1_936));

    let mut next_id = 10u64;
    for turn in 0..40usize {
        agent_a.extend(make_doc(1000 + turn, 256));
        let ra = run_hybrid_req(&mut sched, next_id, agent_a.clone(), false, &tok);
        next_id += 1;
        if turn > 0 {
            assert!(
                ra.cached_tokens >= 16_000 + (turn - 1) * 256,
                "Agent A turn {turn} lost warm prefix: got {}",
                ra.cached_tokens
            );
        }

        agent_b.extend(make_doc(2000 + turn, 256));
        let rb = run_hybrid_req(&mut sched, next_id, agent_b.clone(), false, &tok);
        next_id += 1;
        if turn > 0 {
            assert!(
                rb.cached_tokens >= 16_000 + (turn - 1) * 256,
                "Agent B turn {turn} lost warm prefix: got {}",
                rb.cached_tokens
            );
        }
    }

    // After 80 intervening turns (> 64 slots!), Session L resumes with a 256-token follow-up:
    // MUST hit full 131,056 replay instead of falling back to 1,936 or 0!
    let mut session_l_next = session_l.clone();
    session_l_next.extend(make_doc(999, 256));
    let res_l = run_hybrid_req(&mut sched, next_id, session_l_next, false, &tok);
    assert_eq!(
        res_l.cached_tokens, 131_056,
        "paused 131K Session L must survive 80 intervening agent turns on a 64-slot pool"
    );

    // Periodic mid-prompt checkpoints MUST NOT be starved to zero either!
    let hc = sched.hybrid_cache.as_ref().unwrap();
    assert!(
        hc.periodic_count() >= 1,
        "Periodic reserve must survive 80 agent turns (got {})",
        hc.periodic_count()
    );
    assert_eq!(hc.len() + hc.free_gdn_slots(), 64);
    let tiers = sched.hybrid_cache_tier_metrics().unwrap();
    assert_eq!(tiers.capacity, 64);
    assert!(tiers.endpoint_count >= 1 && tiers.periodic_count >= 1);
}
