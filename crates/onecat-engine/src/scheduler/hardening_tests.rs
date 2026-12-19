// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Regression tests for Track 2 scheduler hardening (P0-1, P0-3, P0-5, P0-6,
// P1-9, P1-10, P1-11, P1-13, P1-15, P1-16).

use std::sync::Arc;

use onecat_kv::PagedKvPool;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::{ContinuousScheduler, ScheduledWork};
use crate::request::{
    CancellationToken, FinishReason, GenerateRequest, SamplingParams, TokenMaskProvider,
    TokenOutput,
};

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..128u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn make_req(
    id: u64,
    prompt: Vec<i32>,
    sampling: SamplingParams,
    token_mask: Option<Arc<dyn TokenMaskProvider>>,
) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    (
        GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: prompt,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling,
            token_mask,
            prefix_leader_id: None,
            priority: 0,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

#[test]
fn p0_1_hicache_prefetch_ops_survive_cancel_and_drain_into_next_step_and_unpin() {
    let tok = dummy_tokenizer();
    let bpb = 4096usize;
    let kv = PagedKvPool::new(6, 4, true);
    let mut sched = ContinuousScheduler::new(kv, 8, 2, 16, 128, true, 0, 0, vec![127])
        .with_hicache(32 * bpb, bpb);

    // 1. Seed Prompt A (13 tokens -> 3 blocks cached in L1) and evict all 3 into L2.
    let prompt_a: Vec<i32> = (1..=13).collect();
    let (ra, _rxa) = make_req(
        1,
        prompt_a,
        SamplingParams {
            max_tokens: 1,
            ..SamplingParams::default()
        },
        None,
    );
    sched.enqueue(ra);
    let ScheduledWork::Standard(sa) = sched.schedule_next().unwrap() else {
        panic!("expected seed A");
    };
    sched.commit_step(&sa, &[5], &tok);

    let filler: Vec<i32> = (200..224).collect();
    let (rf, _rxf) = make_req(
        2,
        filler,
        SamplingParams {
            max_tokens: 1,
            ..SamplingParams::default()
        },
        None,
    );
    sched.enqueue(rf);
    while let Some(ScheduledWork::Standard(sf)) = sched.schedule_next() {
        let n = sf.seqs.len();
        sched.commit_step(&sf, &vec![6; n], &tok);
    }
    let hashes_a = sched
        .kv_pool
        .compute_block_hashes(&(1..=12).collect::<Vec<_>>());
    assert!(sched.kv_pool.hicache().unwrap().contains(hashes_a[0]));

    // 2. Admit seq 3 matching L2 Prompt A directly via admit_waiting(), then IMMEDIATELY cancel
    //    seq 3 before its prefill step is ever built!
    let mut prompt_a2: Vec<i32> = (1..=12).collect();
    prompt_a2.push(70);
    let (r3, _rx3) = make_req(
        3,
        prompt_a2,
        SamplingParams {
            max_tokens: 2,
            ..SamplingParams::default()
        },
        None,
    );
    let cancel3 = r3.cancel.clone();
    sched.enqueue(r3);
    sched.admit_waiting();
    assert_eq!(sched.running_count(), 1);
    assert_eq!(sched.pending_hicache_prefetch.len(), 3);
    assert_eq!(
        sched.kv_pool.hicache().unwrap().in_flight_pins(hashes_a[0]),
        1
    );

    cancel3.cancel();

    // 3. Enqueue an unrelated cold seq 4: evict_cancelled removes seq 3, yet scheduler-level
    //    pending_hicache_prefetch MUST still drain into seq 4's step so the RadixCache L1
    //    blocks committed during seq 3's admission are populated by H2D DMA and unpinned!
    let (r4, _rx4) = make_req(
        4,
        vec![90, 91, 92, 93],
        SamplingParams {
            max_tokens: 1,
            ..SamplingParams::default()
        },
        None,
    );
    sched.enqueue(r4);
    let ScheduledWork::Standard(s4) = sched.schedule_next().unwrap() else {
        panic!("expected prefill step for seq 4");
    };
    assert_eq!(s4.seqs.len(), 1);
    assert_eq!(s4.seqs[0].seq_id, 4);
    assert_eq!(
        s4.hicache_prefetch_ops.len(),
        3,
        "cancelling seq 3 must never drop HiCache prefetch ops for committed RadixCache blocks"
    );
    sched.commit_step(&s4, &[9], &tok);
    assert_eq!(
        sched.kv_pool.hicache().unwrap().in_flight_pins(hashes_a[0]),
        0,
        "committing the step must release L2 in_flight_pins"
    );
}

#[test]
fn p0_1_hicache_prefetch_drains_into_mtp_round_and_unpins_on_commit() {
    let tok = dummy_tokenizer();
    let bpb = 4096usize;
    let kv = PagedKvPool::new(16, 4, true);
    let mut sched = ContinuousScheduler::new(kv, 32, 4, 32, 128, true, 2, 4, vec![127])
        .with_hicache(32 * bpb, bpb)
        .with_spec_dynamic(false);

    // Run seq 1 through prefill so it is MTP-ready for decode.
    let (r1, _rx1) = make_req(
        1,
        vec![1, 2, 3, 4],
        SamplingParams {
            max_tokens: 5,
            ..SamplingParams::default()
        },
        None,
    );
    sched.enqueue(r1);
    let ScheduledWork::Standard(p1) = sched.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched.commit_step(&p1, &[10], &tok);

    // Manually stage an L2 entry + pinned prefetch op in scheduler.pending_hicache_prefetch.
    let l2 = sched.kv_pool.hicache_mut().unwrap();
    let _ = l2.record_evict(0xDEAD, 0, None, None).unwrap();
    let pf = l2.plan_prefetch(0xDEAD, 15, None).unwrap();
    assert_eq!(l2.in_flight_pins(0xDEAD), 1);
    sched.pending_hicache_prefetch.push(pf);

    // Next work is an MtpRound -> MUST drain pending_hicache_prefetch and unpin on commit!
    let ScheduledWork::MtpRound(mtp) = sched.schedule_next().unwrap() else {
        panic!("expected MtpRound");
    };
    assert_eq!(mtp.hicache_prefetch_ops, vec![pf]);
    let _ = sched.commit_mtp_round(&mtp, &[20, 21], &[20, 21, 22], Some(1), &tok);
    assert_eq!(sched.kv_pool.hicache().unwrap().in_flight_pins(0xDEAD), 0);
}

#[test]
fn p0_3_hybrid_partial_l2_restore_never_resets_gdn_mid_prompt() {
    let tok = dummy_tokenizer();
    let bpb = 4096usize;
    // L1 has 6 blocks (24 tokens).
    let kv = PagedKvPool::new(6, 4, true);
    let mut sched = ContinuousScheduler::new(kv, 8, 2, 32, 128, true, 0, 0, vec![127])
        .with_hybrid_prefix_cache(9, 4)
        .with_hicache(32 * bpb, bpb);

    // Seed Prompt A (14 tokens -> 3 full blocks [0..12) with GDN checkpoint at block 3 = tok 12).
    let prompt_a: Vec<i32> = (1..=14).collect();
    let (r1, _rx1) = make_req(
        1,
        prompt_a,
        SamplingParams {
            max_tokens: 1,
            ..SamplingParams::default()
        },
        None,
    );
    sched.enqueue(r1);
    while let Some(ScheduledWork::Standard(s)) = sched.schedule_next() {
        let n = s.seqs.len();
        sched.commit_step(&s, &vec![5; n], &tok);
    }

    // Evict Prompt A into L2 using a 24-token filler.
    let filler: Vec<i32> = (300..324).collect();
    let (r2, _rx2) = make_req(
        2,
        filler,
        SamplingParams {
            max_tokens: 1,
            ..SamplingParams::default()
        },
        None,
    );
    sched.enqueue(r2);
    while let Some(ScheduledWork::Standard(s)) = sched.schedule_next() {
        let n = s.seqs.len();
        sched.commit_step(&s, &vec![6; n], &tok);
    }

    // Exercise the partial L2 hybrid fallback: a 2-slot L2 cache holds [h0, h1] (GDN on h1)
    // while L1 holds 3 evictable filler blocks + 1 free unhashed block. Restoring h0 consumes
    // the free unhashed block and pins h0, then restoring h1 evicts a filler block into 2-slot L2
    // which evicts unpinned h1 before plan_prefetch(h1), yielding m.cached_blocks == 1 < 2!
    let mut kv2 = PagedKvPool::new(4, 4, true);
    kv2.enable_hicache(2 * bpb, bpb);
    let mut sched2 = ContinuousScheduler::new(kv2, 8, 2, 32, 128, true, 0, 0, vec![127])
        .with_hybrid_prefix_cache(9, 4);
    let p_a: Vec<i32> = (1..=10).collect(); // 2 full blocks (h0, h1), GDN at h1
    let (ra, _rxa) = make_req(
        10,
        p_a,
        SamplingParams {
            max_tokens: 1,
            ..SamplingParams::default()
        },
        None,
    );
    sched2.enqueue(ra);
    while let Some(ScheduledWork::Standard(s)) = sched2.schedule_next() {
        let n = s.seqs.len();
        sched2.commit_step(&s, &vec![5; n], &tok);
    }
    // Evict both blocks of p_a into the 2-slot L2 cache using a 13-token filler (4 blocks:
    // 3 full cached blocks + 1 partial block that frees back as 1 unhashed L1 block on finish).
    let (rf, _rxf) = make_req(
        11,
        (400..413).collect(),
        SamplingParams {
            max_tokens: 1,
            ..SamplingParams::default()
        },
        None,
    );
    sched2.enqueue(rf);
    while let Some(ScheduledWork::Standard(s)) = sched2.schedule_next() {
        let n = s.seqs.len();
        sched2.commit_step(&s, &vec![6; n], &tok);
    }
    let mut p_a2: Vec<i32> = (1..=8).collect();
    p_a2.extend_from_slice(&[20, 21]);
    let plan = sched2.register_admitted_prefix(12, &p_a2, &[], 0).unwrap();
    assert!(
        plan.needs_gdn_reset,
        "partial L2 restore without L1 checkpoint must fall back to GDN reset"
    );
    assert_eq!(
        plan.cached_tokens, 0,
        "Invariant violation: needs_gdn_reset == true MUST imply cached_tokens == 0"
    );
    assert!(plan.pending_gdn_restore.is_none());
    assert_eq!(sched2.pending_hicache_prefetch.len(), 1);
    assert_eq!(
        sched2.pending_hicache_prefetch[0].dst_gdn_snapshot_slot,
        None
    );
    // Verify the full scheduler run on sched (regular L2 hit) also upholds the invariant.
    let mut p_check: Vec<i32> = (1..=12).collect();
    p_check.extend_from_slice(&[30, 31]);
    let plan_ok = sched
        .register_admitted_prefix(20, &p_check, &[], 0)
        .unwrap();
    assert!(!plan_ok.needs_gdn_reset);
    assert_eq!(plan_ok.cached_tokens, 12);
    assert!(plan_ok.pending_gdn_restore.is_some());
}

#[test]
fn p0_5_exact_fit_prompt_admits_on_idle_and_deadlock_guard_rejects_unadmittable() {
    let tok = dummy_tokenizer();
    // 4 blocks * 4 tokens = 16 tokens; prefill_chunk = 32 >= 16 -> exact-fit prompt (16 tokens)
    // previously passed enqueue() (4 <= 4) but failed can_admit_request() (4 > 4 == false)!
    let kv = PagedKvPool::new(4, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 4, 2, 32, 64, false, 0, 0, vec![127]);
    let (r1, mut rx1) = make_req(
        1,
        (1..=16).collect(),
        SamplingParams {
            max_tokens: 1,
            ..SamplingParams::default()
        },
        None,
    );
    sched.enqueue(r1);
    let ScheduledWork::Standard(s1) = sched
        .schedule_next()
        .expect("exact-fit prompt must admit when engine is idle")
    else {
        panic!("expected prefill step");
    };
    assert_eq!(s1.input.num_tokens, 16);
    sched.commit_step(&s1, &[42], &tok);
    let out1 = rx1.try_recv().unwrap();
    assert_eq!(out1.token_id, 42);
    assert_eq!(out1.finish_reason, Some(FinishReason::Length));

    // Defensive deadlock breaker: 0 usable GDN slots makes waiting request un-admittable on idle.
    let kv0 = PagedKvPool::new(4, 4, false);
    let mut sched0 = ContinuousScheduler::new(kv0, 0, 2, 32, 64, false, 0, 0, vec![127]);
    let (r2, mut rx2) = make_req(
        2,
        vec![1, 2, 3, 4],
        SamplingParams {
            max_tokens: 2,
            ..SamplingParams::default()
        },
        None,
    );
    sched0.enqueue(r2);
    assert!(sched0.schedule_next().is_none());
    assert_eq!(sched0.waiting_count(), 1);
    assert_eq!(sched0.reject_unadmittable_waiting(), 1);
    assert_eq!(sched0.waiting_count(), 0);
    let out2 = rx2.try_recv().unwrap();
    assert_eq!(out2.token_id, -1);
    assert_eq!(out2.finish_reason, Some(FinishReason::CapacityExceeded));

    // Over-KV-capacity single prompt rejected at enqueue with CapacityExceeded (never Length).
    let kv_small = PagedKvPool::new(2, 4, false);
    let mut sched_small = ContinuousScheduler::new(kv_small, 4, 2, 32, 64, false, 0, 0, vec![127]);
    let (r3, mut rx3) = make_req(
        3,
        (1..=12).collect(),
        SamplingParams {
            max_tokens: 4,
            ..SamplingParams::default()
        },
        None,
    );
    sched_small.enqueue(r3);
    let out3 = rx3.try_recv().unwrap();
    assert_eq!(out3.token_id, -1);
    assert_eq!(out3.finish_reason, Some(FinishReason::CapacityExceeded));
}

#[test]
fn p0_6_enqueue_rejects_prompt_at_or_above_max_context() {
    let kv = PagedKvPool::new(64, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 4, 2, 32, 16, false, 0, 0, vec![127]);

    // prompt_len == max_context (16) with max_tokens > 0 -> rejected immediately in enqueue!
    let (r1, mut rx1) = make_req(
        1,
        (1..=16).collect(),
        SamplingParams {
            max_tokens: 4,
            ..SamplingParams::default()
        },
        None,
    );
    sched.enqueue(r1);
    assert_eq!(sched.waiting_count(), 0);
    let o1 = rx1.try_recv().unwrap();
    assert_eq!(o1.token_id, -1);
    assert_eq!(o1.finish_reason, Some(FinishReason::Length));
    assert_eq!(o1.prompt_tokens, 16);

    // prompt_len > max_context (20) with max_tokens == 0 -> rejected immediately in enqueue!
    let (r2, mut rx2) = make_req(
        2,
        (1..=20).collect(),
        SamplingParams {
            max_tokens: 0,
            ..SamplingParams::default()
        },
        None,
    );
    sched.enqueue(r2);
    assert_eq!(sched.waiting_count(), 0);
    let o2 = rx2.try_recv().unwrap();
    assert_eq!(o2.token_id, -1);
    assert_eq!(o2.finish_reason, Some(FinishReason::Length));
}

#[test]
fn p1_9_non_spec_mask_disables_mtp_while_thinking_spec_mask_keeps_mtp() {
    struct SingleStepOnlyMask;
    impl TokenMaskProvider for SingleStepOnlyMask {
        fn allowed_token_mask(&self, _prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
            Some(vec![1u8; vocab_size])
        }
    }

    struct ThinkingAwareSpecMask;
    impl TokenMaskProvider for ThinkingAwareSpecMask {
        fn allowed_token_mask(&self, prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
            prefix.contains("</think>").then(|| vec![1u8; vocab_size])
        }

        fn spec_verify_bitmasks(
            &self,
            prefix: &str,
            draft_tokens: &[i32],
            vocab_size: usize,
        ) -> Option<Vec<Option<Vec<u32>>>> {
            if prefix.contains("</think>") {
                let words = vocab_size.div_ceil(32);
                Some(vec![Some(vec![u32::MAX; words]); draft_tokens.len() + 1])
            } else {
                None
            }
        }
    }

    let tok = dummy_tokenizer();
    // 1. SingleStepOnlyMask (does not override spec_verify_bitmasks) MUST stay on 1-token decode.
    let kv1 = PagedKvPool::new(32, 4, false);
    let mut sched1 = ContinuousScheduler::new(kv1, 32, 4, 32, 128, false, 4, 4, vec![127]);
    let (r1, _rx1) = make_req(
        1,
        vec![1, 2, 3],
        SamplingParams {
            max_tokens: 6,
            ..SamplingParams::default()
        },
        Some(Arc::new(SingleStepOnlyMask)),
    );
    sched1.enqueue(r1);
    let ScheduledWork::Standard(p1) = sched1.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched1.commit_step(&p1, &[4], &tok);
    let ScheduledWork::Standard(d1) = sched1.schedule_next().unwrap() else {
        panic!("SingleStepOnlyMask must NOT enter MtpRound without spec_verify_bitmasks support");
    };
    assert!(d1.input.is_pure_decode);
    assert!(d1.seqs[0].token_mask.is_some());

    // 2. ThinkingAwareSpecMask (unconstrained during <think>, spec-verified after </think>)
    //    MUST still accelerate with MtpRound!
    let kv2 = PagedKvPool::new(32, 4, false);
    let mut sched2 = ContinuousScheduler::new(kv2, 32, 4, 32, 128, false, 4, 4, vec![127]);
    let (r2, _rx2) = make_req(
        2,
        vec![1, 2, 3],
        SamplingParams {
            max_tokens: 6,
            ..SamplingParams::default()
        },
        Some(Arc::new(ThinkingAwareSpecMask)),
    );
    sched2.enqueue(r2);
    let ScheduledWork::Standard(p2) = sched2.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched2.commit_step(&p2, &[4], &tok);
    assert!(matches!(
        sched2.schedule_next().unwrap(),
        ScheduledWork::MtpRound(_)
    ));
}

#[test]
fn p1_10_max_tokens_zero_completes_immediately_in_admit_waiting() {
    let kv = PagedKvPool::new(16, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 4, 2, 32, 64, false, 0, 0, vec![127]);
    let (req, mut rx) = make_req(
        1,
        vec![1, 2, 3, 4],
        SamplingParams {
            max_tokens: 0,
            ..SamplingParams::default()
        },
        None,
    );
    sched.enqueue(req);
    assert!(sched.schedule_next().is_none());
    assert_eq!(sched.running_count(), 0);
    assert_eq!(sched.waiting_count(), 0);
    let out = rx.try_recv().unwrap();
    assert_eq!(out.token_id, -1);
    assert_eq!(out.completion_tokens, 0);
    assert_eq!(out.prompt_tokens, 4);
    assert_eq!(out.finish_reason, Some(FinishReason::Length));
}

#[test]
fn p1_11_preemption_readmission_preserves_penalty_counts_for_generated_tokens() {
    let tok = dummy_tokenizer();
    // 3 blocks * 4 tokens = 12 slots: 2 seqs (4 tokens each) prefill -> decode triggers preemption of seq 2!
    let kv = PagedKvPool::new(3, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 4, 2, 32, 64, false, 0, 0, vec![127]);
    let pen_sampling = SamplingParams {
        max_tokens: 3,
        frequency_penalty: 0.5,
        presence_penalty: 0.25,
        ..SamplingParams::default()
    };
    let (r1, _rx1) = make_req(1, vec![1, 2, 3, 4], pen_sampling.clone(), None);
    let (r2, _rx2) = make_req(2, vec![5, 6, 7, 8], pen_sampling, None);
    sched.enqueue(r1);
    sched.enqueue(r2);

    // Step 0: prefill both; seq 2 generates token 6 (also in prompt!) -> penalty_counts[6] == 1.
    let ScheduledWork::Standard(p) = sched.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched.commit_step(&p, &[10, 6], &tok);

    // Step 1: KV tight (2 extra blocks > 1 free) -> seq 2 preempted back to waiting!
    let ScheduledWork::Standard(d1) = sched.schedule_next().unwrap() else {
        panic!("expected decode for seq 1");
    };
    assert_eq!(d1.seqs.len(), 1);
    assert_eq!(d1.seqs[0].seq_id, 1);
    assert_eq!(sched.waiting_count(), 1);
    sched.commit_step(&d1, &[11], &tok);

    // Finish seq 1.
    let ScheduledWork::Standard(d2) = sched.schedule_next().unwrap() else {
        panic!("expected final decode for seq 1");
    };
    sched.commit_step(&d2, &[12], &tok);
    assert_eq!(sched.running_count(), 0);

    // Re-admit preempted seq 2: its penalty_counts MUST restore count 1 for generated token 6!
    let ScheduledWork::Standard(reprefill) = sched.schedule_next().unwrap() else {
        panic!("expected re-prefill of seq 2");
    };
    assert_eq!(reprefill.seqs[0].seq_id, 2);
    let csr = reprefill
        .penalty_csr
        .as_ref()
        .expect("re-prefill must carry penalty CSR");
    let count_of_6 = csr
        .ids
        .iter()
        .zip(csr.counts.iter())
        .find(|&(&id, _)| id == 6)
        .map(|(_, &c)| c);
    let count_of_5 = csr
        .ids
        .iter()
        .zip(csr.counts.iter())
        .find(|&(&id, _)| id == 5)
        .map(|(_, &c)| c);
    assert_eq!(
        count_of_6,
        Some(1),
        "preempted generated token 6 must keep count == 1"
    );
    assert_eq!(count_of_5, Some(0), "prompt-only token 5 must stay 0");
}

#[test]
fn p1_13_and_p1_16_jump_forward_skipped_on_logprobs_and_when_disabled_for_pp() {
    struct ForcedMask;
    impl TokenMaskProvider for ForcedMask {
        fn allowed_token_mask(&self, _prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
            Some(vec![1u8; vocab_size])
        }

        fn forced_tokens(&self, _prefix: &str, _vocab_size: usize) -> Vec<i32> {
            vec![10, 11, 12]
        }
    }

    let tok = dummy_tokenizer();
    // P1-13: logprobs == true skips Jump-Forward.
    let kv1 = PagedKvPool::new(16, 4, false);
    let mut sched1 =
        ContinuousScheduler::new(kv1, 8, 2, 32, 64, false, 0, 0, vec![127]).with_vocab_size(64);
    let (r1, _rx1) = make_req(
        1,
        vec![1, 2, 3],
        SamplingParams {
            max_tokens: 6,
            logprobs: true,
            ..SamplingParams::default()
        },
        Some(Arc::new(ForcedMask)),
    );
    sched1.enqueue(r1);
    let ScheduledWork::Standard(p1) = sched1.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched1.commit_step(&p1, &[4], &tok);
    let ScheduledWork::Standard(d1) = sched1.schedule_next().unwrap() else {
        panic!("expected decode");
    };
    assert!(d1.input.is_pure_decode);
    assert!(d1.seqs[0].jump_forward_tokens.is_empty());

    // P1-13: top_logprobs > 0 skips Jump-Forward.
    let kv2 = PagedKvPool::new(16, 4, false);
    let mut sched2 =
        ContinuousScheduler::new(kv2, 8, 2, 32, 64, false, 0, 0, vec![127]).with_vocab_size(64);
    let (r2, _rx2) = make_req(
        2,
        vec![1, 2, 3],
        SamplingParams {
            max_tokens: 6,
            top_logprobs: 3,
            ..SamplingParams::default()
        },
        Some(Arc::new(ForcedMask)),
    );
    sched2.enqueue(r2);
    let ScheduledWork::Standard(p2) = sched2.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched2.commit_step(&p2, &[4], &tok);
    let ScheduledWork::Standard(d2) = sched2.schedule_next().unwrap() else {
        panic!("expected decode");
    };
    assert!(d2.input.is_pure_decode);
    assert!(d2.seqs[0].jump_forward_tokens.is_empty());

    // P1-16: with_jump_forward(false) (PP mode) skips Jump-Forward even without logprobs.
    let kv3 = PagedKvPool::new(16, 4, false);
    let mut sched3 = ContinuousScheduler::new(kv3, 8, 2, 32, 64, false, 0, 0, vec![127])
        .with_vocab_size(64)
        .with_jump_forward(false);
    let (r3, _rx3) = make_req(
        3,
        vec![1, 2, 3],
        SamplingParams {
            max_tokens: 6,
            ..SamplingParams::default()
        },
        Some(Arc::new(ForcedMask)),
    );
    sched3.enqueue(r3);
    let ScheduledWork::Standard(p3) = sched3.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched3.commit_step(&p3, &[4], &tok);
    let ScheduledWork::Standard(d3) = sched3.schedule_next().unwrap() else {
        panic!("expected 1-token decode when jump_forward is disabled");
    };
    assert!(d3.input.is_pure_decode);
    assert!(d3.seqs[0].jump_forward_tokens.is_empty());
}

#[test]
fn p1_15_commit_pp_spec_step_handles_kv_oom_cleanly_for_sole_and_concurrent_seqs() {
    let tok = dummy_tokenizer();
    // Case A: Sole running seq fills entire 2-block (8-token) KV pool, then DSpark accepts 5 tokens
    // needing a 3rd block -> must finish cleanly with FinishReason::Length (no kv_len desync!).
    let kv = PagedKvPool::new(2, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 4, 2, 32, 64, false, 0, 0, vec![127]);
    let (r1, mut rx1) = make_req(
        1,
        vec![1, 2, 3, 4],
        SamplingParams {
            max_tokens: 20,
            ..SamplingParams::default()
        },
        None,
    );
    sched.enqueue(r1);
    let ScheduledWork::Standard(p1) = sched.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched.commit_step(&p1, &[10], &tok);
    let ScheduledWork::Standard(d1) = sched.schedule_next().unwrap() else {
        panic!("expected decode");
    };
    // d1 allocated slot 4 (block 1, kv_len == 5). Accepting 5 tokens requires slots 5..9 (block 2 -> OOM!).
    let cs = sched.commit_pp_spec_step(&d1, &[vec![11, 12, 13, 14, 15]], None, true, &tok);
    assert_eq!(cs.finished_seqs, 1);
    assert_eq!(sched.running_count(), 0);
    assert_eq!(sched.kv_blocks_free(), 2);
    let mut reasons = Vec::new();
    while let Ok(o) = rx1.try_recv() {
        if let Some(fr) = o.finish_reason {
            reasons.push(fr);
        }
    }
    assert_eq!(reasons, vec![FinishReason::Length]);

    // Case B: Two concurrent seqs in a 4-block (16-token) KV pool: seq 1 & seq 2 each hold 2 blocks
    // (kv_len == 5); seq 2 accepts 5 tokens needing a 5th block -> preempts seq 2 cleanly back to waiting!
    let kv2 = PagedKvPool::new(4, 4, false);
    let mut sched2 = ContinuousScheduler::new(kv2, 4, 2, 32, 64, false, 0, 0, vec![127]);
    let (ra, _rxa) = make_req(
        10,
        vec![1, 2, 3, 4],
        SamplingParams {
            max_tokens: 20,
            ..SamplingParams::default()
        },
        None,
    );
    let (rb, _rxb) = make_req(
        11,
        vec![5, 6, 7, 8],
        SamplingParams {
            max_tokens: 20,
            ..SamplingParams::default()
        },
        None,
    );
    sched2.enqueue(ra);
    sched2.enqueue(rb);
    let ScheduledWork::Standard(pb) = sched2.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched2.commit_step(&pb, &[20, 21], &tok);
    let ScheduledWork::Standard(db) = sched2.schedule_next().unwrap() else {
        panic!("expected decode");
    };
    assert_eq!(db.seqs.len(), 2);
    assert_eq!(sched2.kv_blocks_free(), 0);
    // Seq 10 accepts 1 token (no extra block); Seq 11 accepts 5 tokens (needs extra block -> preempted!).
    let _ =
        sched2.commit_pp_spec_step(&db, &[vec![30], vec![31, 32, 33, 34, 35]], None, true, &tok);
    assert_eq!(sched2.running_count(), 1);
    assert_eq!(sched2.waiting_count(), 1);
    assert_eq!(sched2.active_generated_len(10), Some(2));
    assert_eq!(sched2.active_generated_len(11), None);
}
