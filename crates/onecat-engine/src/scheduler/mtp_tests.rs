// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Regression tests for P0-08 (MTP slot bounds), P0-10 (RadixCache draft-KV
// rollback), P0-04 (3D M-RoPE position delta on Qwen3.5 vs Qwen4), and OOM preemption accounting.

use onecat_kv::PagedKvPool;
use onecat_plan::ModelFamily;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::{ContinuousScheduler, ScheduledWork};
use crate::request::{
    CancellationToken, FinishReason, GenerateRequest, SamplingParams, TokenLogprobInfo,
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
    max_tokens: usize,
    mrope_positions: Option<Vec<[i32; 3]>>,
    mrope_position_delta: i32,
) -> (
    GenerateRequest,
    mpsc::UnboundedReceiver<crate::request::TokenOutput>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    (
        GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: prompt,
            vision_images: Vec::new(),
            mrope_positions,
            mrope_position_delta,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority: 0,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

#[test]
fn p0_08_25_consecutive_c1_mtp_requests_never_exceed_mtp_max_batch() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(128, 16, true);
    // max_concurrency = 64 > mtp_max_batch = 16; before P0-08, request #17 allocated mtp_slot = 16!
    let mut sched = ContinuousScheduler::new(kv, 64, 64, 64, 256, true, 4, 16, vec![127])
        .with_model_family(ModelFamily::Qwen35Dense)
        .with_spec_dynamic(false);

    for req_id in 1..=25u64 {
        let (req, _rx) = make_req(req_id, vec![1, 2, 3, 4], 3, None, 0);
        sched.enqueue(req);

        // 1. Prefill step
        let Some(ScheduledWork::Standard(prefill)) = sched.schedule_next() else {
            panic!("expected prefill step for request {req_id}");
        };
        let p_slot = prefill.input.mtp_seq_slots[0];
        assert!(
            (0..16).contains(&p_slot),
            "request {req_id} prefill mtp_slot {p_slot} out of bounds 0..16"
        );
        sched.commit_step(&prefill, &[10], &tok);

        // 2. MTP round step
        let Some(ScheduledWork::MtpRound(mtp)) = sched.schedule_next() else {
            panic!("expected MtpRound for request {req_id}");
        };
        let r_slot = mtp.round.mtp_seq_slots[0];
        assert!(
            (0..16).contains(&r_slot),
            "request {req_id} MtpRound mtp_slot {r_slot} out of bounds 0..16"
        );
        let drafts = vec![20, 21, 22, 23];
        let verify = vec![20, 21, 99, 23, 24];
        let (_cs, _sync) = sched.commit_mtp_round(&mtp, &drafts, &verify, Some(1), &tok);
        assert_eq!(sched.running_count(), 0);
    }
}

#[test]
fn p0_10_mtp_partial_accept_rolls_back_draft_kv_block_before_radix_commit() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(32, 4, true);
    let mut sched = ContinuousScheduler::new(kv, 8, 4, 32, 128, true, 4, 4, vec![127])
        .with_model_family(ModelFamily::Qwen35Dense)
        .with_spec_dynamic(false);

    // 3-token prompt -> after prefill kv_len = 3, samples token 13 (max_tokens = 3 so
    // remaining = 2 >= 2 triggers an MTP round).
    let (req1, mut rx1) = make_req(1, vec![10, 11, 12], 3, None, 0);
    sched.enqueue(req1);

    let Some(ScheduledWork::Standard(prefill)) = sched.schedule_next() else {
        panic!("expected prefill");
    };
    sched.commit_step(&prefill, &[13], &tok);

    // MTP round allocates across block boundary (slots 3..=7 -> block 0 + block 1).
    let Some(ScheduledWork::MtpRound(mtp)) = sched.schedule_next() else {
        panic!("expected MtpRound");
    };
    assert_eq!(mtp.round.mtp_steps, 4);
    assert_eq!(mtp.round.max_blocks_per_seq, 2);

    // Partial accept j = 0 (first draft 20 rejected -> bonus token 127 is EOS!).
    // Only slot 3 (token 13) is accepted in KV (kv_len = 4 -> 1 block); block 1 with rejected
    // draft tokens [20, 21, 22, 23] MUST be rolled back and NEVER committed into RadixCache!
    let drafts = vec![20, 21, 22, 23];
    let verify = vec![127, 21, 22, 23, 24];
    let (_cs, _sync) = sched.commit_mtp_round(&mtp, &drafts, &verify, Some(1), &tok);
    assert_eq!(sched.running_count(), 0);
    let t1 = rx1.try_recv().unwrap();
    let t2 = rx1.try_recv().unwrap();
    assert_eq!(t1.token_id, 13);
    assert_eq!(t2.token_id, 127);
    assert_eq!(t2.finish_reason, Some(FinishReason::Stop));

    // Follow-up prompt sharing [10, 11, 12, 13] + the rejected draft block [20, 21, 22, 23] + 50:
    // MUST hit ONLY block 0 (4 tokens), NEVER block 1 (rejected draft tokens)!
    let (req2, _rx2) = make_req(2, vec![10, 11, 12, 13, 20, 21, 22, 23, 50], 2, None, 0);
    sched.enqueue(req2);
    let Some(ScheduledWork::Standard(p2)) = sched.schedule_next() else {
        panic!("expected follow-up prefill");
    };
    // 4 tokens cached (block 0), 5 uncached tokens remaining [20, 21, 22, 23, 50].
    assert_eq!(p2.input.num_tokens, 5);
    assert_eq!(p2.input.token_ids, vec![20, 21, 22, 23, 50]);
    assert_eq!(p2.input.positions[0], 4);
}

#[test]
fn p0_04_mrope_position_delta_decoupled_for_qwen4_and_direct_for_qwen35() {
    let tok = dummy_tokenizer();
    let prompt: Vec<i32> = (1..=10).collect();
    // Simulate a 10-token VLM prompt whose max 3D coord is 3 -> delta = 3 + 1 - 10 = -6.
    let mrope_pos: Vec<[i32; 3]> = vec![
        [0, 0, 0],
        [1, 1, 1],
        [1, 1, 2],
        [1, 2, 1],
        [1, 2, 2],
        [2, 1, 1],
        [2, 1, 2],
        [2, 2, 1],
        [2, 2, 2],
        [3, 3, 3],
    ];
    let delta = -6i32;

    for family in [ModelFamily::Qwen35Dense, ModelFamily::Qwen4Moe] {
        let kv = PagedKvPool::new(64, 16, false);
        let mut sched = ContinuousScheduler::new(kv, 8, 4, 32, 128, false, 0, 0, vec![127])
            .with_model_family(family);
        let (req, _rx) = make_req(1, prompt.clone(), 4, Some(mrope_pos.clone()), delta);
        sched.enqueue(req);

        // Prefill carries exact 3D M-RoPE positions.
        let Some(ScheduledWork::Standard(prefill)) = sched.schedule_next() else {
            panic!("expected prefill for {family:?}");
        };
        assert_eq!(
            prefill.input.mrope_positions.as_deref(),
            Some(mrope_pos.as_slice())
        );
        sched.commit_step(&prefill, &[50], &tok);

        // Decode step: kv_len = 10 -> physical KV pos = 10, RoPE pos = 10 + (-6) = 4.
        let Some(ScheduledWork::Standard(dec)) = sched.schedule_next() else {
            panic!("expected decode for {family:?}");
        };
        assert!(dec.input.is_pure_decode);
        assert_eq!(dec.input.seq_lens, vec![11]);
        if family == ModelFamily::Qwen4Moe {
            // Qwen4 QSA requires physical KV position in `positions` + separate `rope_pos_deltas`.
            assert_eq!(dec.input.positions, vec![10]);
            assert_eq!(dec.input.rope_pos_deltas, vec![delta]);
        } else {
            assert_eq!(dec.input.positions, vec![4]);
            assert!(dec.input.rope_pos_deltas.is_empty());
        }
    }
}

#[test]
fn kv_oom_preemption_preserves_generated_tokens_and_extrapolates_mrope() {
    let tok = dummy_tokenizer();
    // 4 blocks * 4 tokens = 16 slots total:
    // Req 1 needs 1 block for prompt (4 toks) + grows into 2nd block; Req 2 needs 2 blocks (8 toks).
    // Once both decode, KV fills and Req 2 (lowest priority / newest) is preempted and re-prefilled!
    let kv = PagedKvPool::new(4, 4, false);
    let mut sched = ContinuousScheduler::new(kv, 4, 4, 32, 64, false, 0, 0, vec![127])
        .with_model_family(ModelFamily::Qwen35Dense);

    let (req1, mut rx1) = make_req(1, vec![1, 2, 3, 4], 5, None, 0);
    let mrope2 = vec![
        [0, 0, 0],
        [1, 1, 1],
        [1, 1, 2],
        [1, 2, 1],
        [2, 2, 2],
        [3, 3, 3],
        [4, 4, 4],
        [5, 5, 5],
    ];
    // delta = 5 + 1 - 8 = -2
    let (req2, mut rx2) = make_req(2, vec![10, 11, 12, 13, 14, 15, 16, 17], 4, Some(mrope2), -2);
    sched.enqueue(req1);
    sched.enqueue(req2);

    let mut saw_preempted_reprefill = false;
    for step_idx in 0..40 {
        let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
            break;
        };
        if !step.input.is_pure_decode
            && let Some(meta_idx) = step.seqs.iter().position(|s| s.seq_id == 2)
            && step.seqs[meta_idx].chunk_tokens > 8
        {
            // Re-prefill of preempted Req 2 includes its already-generated tokens AND
            // extrapolated 3D M-RoPE coordinates past original prompt length 8!
            saw_preempted_reprefill = true;
            let seq_start = step.input.query_start_loc[meta_idx] as usize;
            let mp =
                step.input.mrope_positions.as_ref().expect(
                    "preempted VLM re-prefill must preserve and extrapolate mrope_positions",
                );
            assert_eq!(mp.len(), step.input.num_tokens as usize);
            // Token index 8 of Req 2 extrapolates from last coord [5, 5, 5] -> [6, 6, 6]!
            assert_eq!(mp[seq_start + 8], [6, 6, 6]);
        }
        let sampled = vec![20 + step_idx; step.seqs.len()];
        sched.commit_step(&step, &sampled, &tok);
    }

    assert!(
        saw_preempted_reprefill,
        "expected KV OOM preemption and re-prefill of Req 2"
    );

    let mut out1 = Vec::new();
    while let Ok(t) = rx1.try_recv() {
        out1.push(t);
    }
    let mut out2 = Vec::new();
    while let Ok(t) = rx2.try_recv() {
        out2.push(t);
    }
    assert_eq!(out1.len(), 5);
    assert_eq!(
        out1.last().unwrap().finish_reason,
        Some(FinishReason::Length)
    );
    // Preempted Req 2 MUST respect exact max_tokens = 4 (preserving generated_tokens across preemption!)
    assert_eq!(out2.len(), 4);
    assert_eq!(
        out2.last().unwrap().finish_reason,
        Some(FinishReason::Length)
    );
}

#[test]
fn mtp_round_propagates_top_logprobs_for_every_accepted_token() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(64, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 32, 8, 32, 128, true, 3, 8, vec![127])
        .with_model_family(ModelFamily::Qwen35Dense)
        .with_spec_dynamic(false);

    let (mut req, mut rx) = make_req(1, vec![1, 2, 3, 4], 4, None, 0);
    req.sampling.logprobs = true;
    req.sampling.top_logprobs = 2;
    sched.enqueue(req);

    // 1. Prefill step
    let Some(ScheduledWork::Standard(prefill)) = sched.schedule_next() else {
        panic!("expected prefill");
    };
    sched.commit_step(&prefill, &[10], &tok);
    let t0 = rx.try_recv().unwrap();
    assert_eq!(t0.token_id, 10);

    // 2. Speculative MTP round must remain enabled for top_logprobs <= MAX_TOP_LOGPROBS!
    let Some(ScheduledWork::MtpRound(mtp)) = sched.schedule_next() else {
        panic!("expected MtpRound when top_logprobs = 2");
    };
    assert!(mtp.round.materialize_logits);
    assert!(!mtp.all_pure_greedy);

    let drafts = vec![20, 21, 22];
    let verify = vec![20, 21, 35, -1];
    let counts = vec![3i32];
    let lps = vec![
        Some(TokenLogprobInfo {
            logprob: -0.1,
            top_logprobs: vec![(20, -0.1), (90, -2.1)],
        }),
        Some(TokenLogprobInfo {
            logprob: -0.2,
            top_logprobs: vec![(21, -0.2), (91, -1.8)],
        }),
        Some(TokenLogprobInfo {
            logprob: -0.35,
            top_logprobs: vec![(35, -0.35), (22, -1.1)],
        }),
        Some(TokenLogprobInfo {
            logprob: f32::NEG_INFINITY,
            top_logprobs: Vec::new(),
        }),
    ];
    let (_cs, _sync) = sched.commit_mtp_round_with_counts(
        &mtp,
        &drafts,
        &verify,
        Some(&counts),
        Some(&lps),
        Some(1),
        &tok,
    );

    let mut emitted = Vec::new();
    while let Ok(t) = rx.try_recv() {
        emitted.push(t);
    }
    assert_eq!(emitted.len(), 3);
    assert_eq!(emitted[0].token_id, 20);
    assert_eq!(
        emitted[0].logprob_info.as_ref().unwrap().top_logprobs,
        vec![(20, -0.1), (90, -2.1)]
    );
    assert_eq!(emitted[1].token_id, 21);
    assert_eq!(
        emitted[1].logprob_info.as_ref().unwrap().top_logprobs,
        vec![(21, -0.2), (91, -1.8)]
    );
    assert_eq!(emitted[2].token_id, 35);
    assert_eq!(
        emitted[2].logprob_info.as_ref().unwrap().top_logprobs,
        vec![(35, -0.35), (22, -1.1)]
    );
}

#[test]
fn scheduler_preserves_each_requests_seed_through_prefill_and_mtp() {
    use crate::engine::sampler::derive_seq_seed;
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(128, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 64, 8, 64, 256, true, 4, 8, vec![127])
        .with_model_family(ModelFamily::Qwen35Dense)
        .with_spec_dynamic(false);
    let mut receivers = Vec::new();
    for (id, seed) in [(1, 41), (2, u64::MAX)] {
        let (mut req, rx) = make_req(id, vec![id as i32, 2, 3, 4], 10, None, 0);
        req.sampling.seed = seed;
        req.sampling.temperature = 0.8;
        req.sampling.top_k = 40;
        sched.enqueue(req);
        receivers.push(rx);
    }
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("expected prefill");
    };
    assert_eq!(
        step.seqs.iter().map(|s| s.seed).collect::<Vec<_>>(),
        [41, u64::MAX]
    );
    sched.commit_step(&step, &[10, 11], &tok);
    let Some(ScheduledWork::MtpRound(round)) = sched.schedule_next() else {
        panic!("expected MTP");
    };
    assert_eq!(
        round.seeds,
        [derive_seq_seed(41, 1), derive_seq_seed(u64::MAX, 1)]
    );
}

#[test]
fn mixed_decode_preserves_base_draft_frontier_seed_and_penalty_rows() {
    let tok = dummy_tokenizer();
    let mut scheduler = ContinuousScheduler::new(
        PagedKvPool::new(128, 16, false),
        32,
        4,
        256,
        2048,
        false,
        4,
        1,
        vec![127],
    )
    .with_spec_dynamic(true);
    let (mut odd, _odd_rx) = make_req(9, vec![42; 10], 6, None, 0);
    odd.sampling.top_logprobs = crate::request::MAX_TOP_LOGPROBS + 1;
    let (mut normal, _normal_rx) = make_req(10, vec![13; 8], 12, None, 0);
    normal.sampling.seed = 42;
    normal.sampling.repetition_penalty = 1.1;
    scheduler.enqueue(odd);
    scheduler.enqueue(normal);
    let Some(ScheduledWork::Standard(p)) = scheduler.schedule_next() else {
        panic!()
    };
    assert_eq!(p.input.mtp_seq_slots, [-1, 0]);
    scheduler.commit_step(&p, &[22, 33], &tok);
    for n in 0..3 {
        let Some(ScheduledWork::MtpRound(round)) = scheduler.schedule_next() else {
            panic!()
        };
        assert_eq!(round.seq_ids, [10]);
        assert_eq!(round.round.mtp_seq_slots, [0]);
        assert_eq!(
            round.seeds,
            [crate::engine::sampler::derive_seq_seed(42, 1 + n)]
        );
        let penalties = round.penalty_csr.as_ref().unwrap();
        assert!(penalties.ids.contains(&13) && !penalties.ids.contains(&42));
        scheduler.commit_mtp_round(&round, &[4, 5, 6, 7], &[11, 5, 6, 7, 8], None, &tok);
        let Some(ScheduledWork::Standard(step)) = scheduler.schedule_next() else {
            panic!()
        };
        assert!(step.input.is_pure_decode);
        assert_eq!(step.seqs.len(), 1);
        assert_eq!(step.seqs[0].seq_id, 9);
        scheduler.commit_step(&step, &[17], &tok);
    }
}

#[test]
fn long_prompt_yields_to_existing_stream_and_cancellation_releases_turn() {
    let tok = dummy_tokenizer();
    for k in [0, 4] {
        let mut sch = ContinuousScheduler::new(
            PagedKvPool::new(512, 16, false),
            32,
            4,
            1024,
            4096,
            false,
            k,
            4,
            vec![127],
        );
        let (req, _rx) = make_req(1, vec![10; 8], 30, None, 0);
        sch.enqueue(req);
        let Some(ScheduledWork::Standard(p)) = sch.schedule_next() else {
            panic!()
        };
        sch.commit_step(&p, &[11], &tok);
        let (long, long_rx) = make_req(2, vec![12; 3200], 10, None, 0);
        sch.enqueue(long);
        sch.observe_prefill(1024, 0.9);
        for _ in 0..3 {
            let Some(ScheduledWork::Standard(p)) = sch.schedule_next() else {
                panic!()
            };
            assert!(!p.input.is_pure_decode);
            assert_eq!(p.input.num_tokens, 512);
            assert_eq!(p.seqs[0].seq_id, 2);
            sch.commit_step(&p, &[1], &tok);
            match sch.schedule_next().unwrap() {
                ScheduledWork::Standard(d) => {
                    assert_eq!(k, 0);
                    assert!(d.input.is_pure_decode);
                    assert_eq!(d.seqs[0].seq_id, 1);
                    sch.commit_step(&d, &[11], &tok);
                }
                ScheduledWork::MtpRound(d) => {
                    assert_eq!(k, 4);
                    assert_eq!(d.seq_ids, [1]);
                    sch.commit_mtp_round(&d, &[1; 4], &[11; 5], None, &tok);
                }
            }
        }
        assert_eq!(sch.policy_counts().2, 3);
        drop(long_rx);
        assert!(sch.schedule_next().is_some());
        assert_eq!(sch.running_count(), 1);
        assert_eq!(sch.kv_pool.seq_len(2), 0);
    }
}

#[test]
fn dynamic_width_is_checked_against_context_and_state_before_reservation() {
    let tok = dummy_tokenizer();
    for (dynamic, family, expected) in [
        (true, ModelFamily::Qwen35Dense, 2),
        (false, ModelFamily::Qwen35Dense, 0),
        (true, ModelFamily::Qwen4Moe, 2),
        (false, ModelFamily::Qwen4Moe, 0),
    ] {
        let mut sch = ContinuousScheduler::new(
            PagedKvPool::new(2, 4, false),
            4,
            1,
            32,
            8,
            false,
            4,
            1,
            vec![127],
        )
        .with_model_family(family)
        .with_spec_dynamic(dynamic);
        let (req, _rx) = make_req(1, vec![2; 5], 8, None, 0);
        sch.enqueue(req);
        let Some(ScheduledWork::Standard(p)) = sch.schedule_next() else {
            panic!()
        };
        sch.commit_step(&p, &[11], &tok);
        match sch.schedule_next().unwrap() {
            ScheduledWork::Standard(d) => {
                assert_eq!(expected, 0);
                assert!(d.input.is_pure_decode);
            }
            ScheduledWork::MtpRound(round) => {
                assert_eq!(round.round.mtp_steps, expected);
                assert_eq!(round.round.out_state_slots.len(), 3);
                assert_eq!(round.round.max_kv_len, 8);
            }
        }
    }
}

#[test]
fn topk_gt_64_batches_inside_mtp_round_without_b1_split() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(128, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 64, 4, 256, 512, false, 4, 4, vec![127])
        .with_model_family(ModelFamily::Qwen35Dense)
        .with_spec_dynamic(false);

    let (mut r_wide, _rx1) = make_req(1, vec![1, 2, 3, 4], 10, None, 0);
    r_wide.sampling.temperature = 0.7;
    r_wide.sampling.top_k = 128;
    let (mut r_narrow, _rx2) = make_req(2, vec![5, 6, 7, 8], 10, None, 0);
    r_narrow.sampling.temperature = 0.7;
    r_narrow.sampling.top_k = 40;
    sched.enqueue(r_wide);
    sched.enqueue(r_narrow);

    let ScheduledWork::Standard(p) = sched.schedule_next().unwrap() else {
        panic!("expected batched prefill");
    };
    assert_eq!(p.input.mtp_seq_slots, vec![0, 1]);
    sched.commit_step(&p, &[10, 11], &tok);

    // Both top_k=128 and top_k=40 MUST decode together in ONE MtpRound (zero B=1 split!).
    let ScheduledWork::MtpRound(mtp) = sched.schedule_next().unwrap() else {
        panic!("expected batched MtpRound containing top_k=128");
    };
    assert_eq!(mtp.seq_ids, vec![1, 2]);
    assert_eq!(mtp.round.num_seqs, 2);
    assert!(mtp.round.materialize_logits);
    assert!(!mtp.all_pure_greedy);
}

#[test]
fn draft_width_enforces_hard_zero_eager_captured_spec_ks() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(128, 16, false);
    // Captured graphs ONLY cover k in [7, 3] (NOT 1!) for buckets 1 and 4.
    let mut sched = ContinuousScheduler::new(kv, 64, 4, 256, 512, false, 7, 4, vec![127])
        .with_model_family(ModelFamily::Qwen35Dense)
        .with_spec_dynamic(true)
        .with_captured_spec_ks(vec![(1, vec![7, 3]), (4, vec![7, 3])]);

    let (req, _rx) = make_req(1, vec![1, 2, 3, 4], 64, None, 0);
    sched.enqueue(req);
    let ScheduledWork::Standard(p) = sched.schedule_next().unwrap() else {
        panic!("expected prefill");
    };
    sched.commit_step(&p, &[10], &tok);

    // Force 12 consecutive 0-draft-accept rounds so raw hysteresis wants min_k=1.
    let mut observed_ks = Vec::new();
    for _ in 0..12 {
        let ScheduledWork::MtpRound(mtp) = sched.schedule_next().unwrap() else {
            panic!("expected MtpRound");
        };
        let k = mtp.round.mtp_steps as usize;
        assert!(
            k == 7 || k == 3,
            "Hard Zero-Eager violation: selected uncaptured k={k}"
        );
        observed_ks.push(k);
        let drafts = vec![20; k];
        let verify = vec![99; k + 1];
        let _ = sched.commit_mtp_round(&mtp, &drafts, &verify, Some(1), &tok);
    }
    assert!(
        observed_ks.contains(&3),
        "expected step-down to captured k=3"
    );
    assert!(
        !observed_ks.contains(&1),
        "uncaptured k=1 must NEVER be selected"
    );
}

#[test]
fn greedy_dynamic_spec_replays_identical_k_trajectory_across_runs_and_logprobs() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(128, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 64, 4, 256, 512, false, 7, 4, vec![127])
        .with_model_family(ModelFamily::Qwen4Moe)
        .with_spec_dynamic(true)
        .with_captured_spec_ks(vec![(1, vec![7, 3, 1]), (2, vec![7, 3, 1])]);

    // Scripted low-acceptance pattern mimicking creative prose (zh_story).
    let accepts = [0usize, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0];
    let mut runs = Vec::new();
    for (run_idx, want_logprobs) in [false, false, false, true, true].into_iter().enumerate() {
        let seq_id = (run_idx + 1) as u64;
        let (mut req, _rx) = make_req(seq_id, vec![1, 2, 3, 4], 64, None, 0);
        req.sampling.temperature = 0.0;
        req.sampling.seed = 42;
        if want_logprobs {
            req.sampling.logprobs = true;
            req.sampling.top_logprobs = 2;
        }
        sched.enqueue(req);
        let ScheduledWork::Standard(p) = sched.schedule_next().unwrap() else {
            panic!("expected prefill");
        };
        sched.commit_step(&p, &[10], &tok);

        let mut ks = Vec::new();
        for (step, &acc_target) in accepts.iter().enumerate() {
            let ScheduledWork::MtpRound(mtp) = sched.schedule_next().unwrap() else {
                panic!("expected MtpRound");
            };
            let k = mtp.round.mtp_steps as usize;
            ks.push(k);
            // Simulate noisy wall-clock sample retirement (including PLE stalls).
            let fake_start = std::time::Instant::now()
                - std::time::Duration::from_millis(if (run_idx + step) % 3 == 0 { 180 } else { 9 });
            sched.start_sync_sample(&mtp, fake_start);
            sched.retire_sync_sample();

            let acc = acc_target.min(k);
            let drafts = vec![20; k];
            let mut verify = vec![99; k + 1];
            verify[..acc].fill(20);
            let _ = sched.commit_mtp_round(&mtp, &drafts, &verify, Some(acc + 1), &tok);
        }
        // Finish sequence cleanly so its per-sequence state is evicted.
        let ScheduledWork::MtpRound(end_mtp) = sched.schedule_next().unwrap() else {
            panic!("expected final MtpRound");
        };
        let end_k = end_mtp.round.mtp_steps as usize;
        let _ = sched.commit_mtp_round(
            &end_mtp,
            &vec![20; end_k],
            &vec![127; end_k + 1],
            Some(1),
            &tok,
        );
        runs.push(ks);
    }

    for (idx, ks) in runs.iter().enumerate().skip(1) {
        assert_eq!(ks, &runs[0], "replay {idx} selected different K trajectory");
    }
    assert_eq!(runs[0][0], 7);
    assert!(
        runs[0].contains(&3) || runs[0].contains(&1),
        "expected genuine dynamic narrowing on low-accept greedy prompt, got {:?}",
        runs[0]
    );
}

#[test]
fn sjf_short_request_fast_lane_and_tight_lpm_wait_and_queue_telemetry() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(512, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 1, 1024, 2048, true, 0, 0, vec![127]);
    assert_eq!(sched.lpm_max_wait_steps, 6);

    // Seed RadixCache with a 304-token prefix (> 256 tokens -> long prompt!).
    let shared_long: Vec<i32> = (1..=304).map(|i| (i % 60) + 1).collect();
    let mut seed_prompt = shared_long.clone();
    seed_prompt.push(77);
    let (seed, _srx) = make_req(1, seed_prompt, 1, None, 0);
    sched.enqueue(seed);
    let ScheduledWork::Standard(sp) = sched.schedule_next().unwrap() else {
        panic!("expected seed prefill");
    };
    sched.commit_step(&sp, &[10], &tok);

    // Enqueue 2 long LPM-hitting prompts (> 256 tokens) and 1 cold short prompt (<= 256 tokens).
    let mut long1 = shared_long.clone();
    long1.push(80);
    let mut long2 = shared_long;
    long2.push(81);
    let (r_short, _rxs) = make_req(2, vec![90, 91, 92, 93, 94], 1, None, 0);
    let (r_long1, _rxl1) = make_req(3, long1, 1, None, 0);
    let (r_long2, _rxl2) = make_req(4, long2, 1, None, 0);
    sched.enqueue(r_short);
    sched.enqueue(r_long1);
    sched.enqueue(r_long2);

    // Admission 1: LPM admits long1 (id=3) first -> flags waiting short req (id=2) as bypassed_by_long!
    let ScheduledWork::Standard(a1) = sched.schedule_next().unwrap() else {
        panic!("expected a1");
    };
    assert_eq!(a1.seqs[0].seq_id, 3);
    sched.commit_step(&a1, &[10], &tok);

    // Admission 2: SJF short-request fast-lane promotes short req (id=2) AHEAD of cached long2 (id=4)!
    let ScheduledWork::Standard(a2) = sched.schedule_next().unwrap() else {
        panic!("expected a2");
    };
    assert_eq!(a2.seqs[0].seq_id, 2);
    sched.commit_step(&a2, &[10], &tok);

    // Admission 3: remaining cached long2 (id=4) runs next.
    let ScheduledWork::Standard(a3) = sched.schedule_next().unwrap() else {
        panic!("expected a3");
    };
    assert_eq!(a3.seqs[0].seq_id, 4);
    sched.commit_step(&a3, &[10], &tok);

    assert!(sched.last_queue_wait_ms() >= 0.0 && sched.last_queue_wait_ms().is_finite());
    assert!(sched.avg_queue_wait_ms() >= 0.0 && sched.avg_queue_wait_ms().is_finite());
}
