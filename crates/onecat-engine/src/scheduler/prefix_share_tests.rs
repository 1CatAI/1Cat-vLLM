// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for RSI-0031 (`n > 1` `prefix_leader_id` read-only co-prefill).

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use onecat_plan::{PrefillLanePlan, PrefillLaneTier};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};

const GIB: u64 = 1024 * 1024 * 1024;

fn lane_plan() -> PrefillLanePlan {
    PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, true, 8, true)
}

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn make_sibling_req(
    id: u64,
    prompt: Vec<i32>,
    max_tokens: usize,
    seed: u64,
    prefix_leader_id: Option<u64>,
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
                temperature: 0.45,
                max_tokens,
                seed,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id,
            priority: 0,
            cancel: cancel.clone(),
            tx,
        },
        cancel,
        rx,
    )
}

#[test]
fn cold_n4_leader_first_then_followers_reuse_prefix_blocks_and_keep_distinct_tails_and_seeds() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(1024, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, true, 0, 0, vec![63]);
    let free_before = sched.kv_blocks_free();

    // 4240 tokens, bs=16 => replay_end = 4224 (264 shared blocks), tail = 16 tokens (block 264).
    let prompt: Vec<i32> = (0..4240).map(|i| i % 50).collect();
    let mut rxs = Vec::new();
    for idx in 0..4u64 {
        let id = idx + 1;
        let leader = (idx > 0).then_some(1);
        let (req, _, rx) = make_sibling_req(id, prompt.clone(), 2, 100 + idx, leader);
        sched.enqueue(req);
        rxs.push(rx);
    }

    // Steps 1..3: ONLY leader (id=1) prefills [0..4240); siblings 2..=4 stay gated without aging.
    let mut total_prefill = 0usize;
    for expected_chunk in [2048i32, 2048, 144] {
        let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
            panic!("expected leader prefill step");
        };
        assert_eq!(step.seqs.len(), 1);
        assert_eq!(step.seqs[0].seq_id, 1);
        assert_eq!(step.input.num_tokens, expected_chunk);
        assert_eq!(sched.waiting_count(), 3);
        assert!(
            sched.waiting.iter().all(|w| w.wait_steps == 0),
            "gated followers must not accumulate wait_steps"
        );
        total_prefill += step.input.num_tokens as usize;
        sched.commit_step(&step, &[10], &tok);
    }

    // Step 4: all 3 followers ungate together, reuse [0..4224), and prefill ONLY 16-token tails.
    let ScheduledWork::Standard(s4) = sched.schedule_next().unwrap() else {
        panic!("expected batched follower tail prefill");
    };
    assert_eq!(sched.running_count(), 4);
    assert_eq!(sched.waiting_count(), 0);
    assert!(!s4.input.is_pure_decode);
    assert_eq!(s4.seqs.len(), 3);
    assert_eq!(s4.input.num_tokens, 48);
    assert_eq!(
        s4.seqs.iter().map(|m| m.sampling.seed).collect::<Vec<_>>(),
        vec![101, 102, 103]
    );
    total_prefill += s4.input.num_tokens as usize;
    assert_eq!(total_prefill, 4240 + 16 * 3);

    // Prefix blocks [0..264) are shared read-only; tail block [264] is private per choice.
    let bt1 = sched.kv_pool.block_table(1).unwrap().to_vec();
    let mut tail_blocks = vec![bt1[264]];
    for fid in [2u64, 3, 4] {
        let btf = sched.kv_pool.block_table(fid).unwrap();
        assert_eq!(&btf[..264], &bt1[..264]);
        tail_blocks.push(btf[264]);
    }
    tail_blocks.sort_unstable();
    tail_blocks.dedup();
    assert_eq!(tail_blocks.len(), 4);

    sched.commit_step(&s4, &[11, 12, 13], &tok);
    assert_eq!(rxs[0].try_recv().unwrap().cached_tokens, 0);
    for rx in &mut rxs[1..] {
        assert_eq!(rx.try_recv().unwrap().cached_tokens, 4224);
    }

    // Step 5: all 4 choices decode together and finish cleanly with zero KV/GDN/detok leaks.
    let ScheduledWork::Standard(s5) = sched.schedule_next().unwrap() else {
        panic!("expected 4-way decode step");
    };
    assert!(s5.input.is_pure_decode);
    assert_eq!(s5.seqs.len(), 4);
    sched.commit_step(&s5, &[20, 21, 22, 23], &tok);
    assert_eq!(sched.running_count(), 0);
    assert_eq!(sched.kv_blocks_free(), free_before);
    assert_eq!(sched.free_gdn_slots.len(), 16);
    assert!(sched.detok_states.is_empty());
}

#[test]
fn warm_n4_admits_all_four_immediately_with_zero_wait() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(1024, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 4096, 8192, true, 0, 0, vec![63]);

    let prompt: Vec<i32> = (0..4240).map(|i| (i + 3) % 50).collect();
    let (warm_req, _, _rx_w) = make_sibling_req(1, prompt.clone(), 1, 7, None);
    sched.enqueue(warm_req);
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        let sampled = vec![5i32; step.seqs.len()];
        sched.commit_step(&step, &sampled, &tok);
    }

    let mut keep = Vec::new();
    for idx in 0..4u64 {
        let id = 10 + idx;
        let leader = (idx > 0).then_some(10);
        let (req, _, rx) = make_sibling_req(id, prompt.clone(), 2, 200 + idx, leader);
        sched.enqueue(req);
        keep.push(rx);
    }
    let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
        panic!("expected immediate 4-way warm tail prefill");
    };
    assert_eq!(step.seqs.len(), 4);
    assert_eq!(step.input.num_tokens, 64);
    assert_eq!(sched.waiting_count(), 0);
}

#[test]
fn leader_cancel_failover_promotes_sibling_one_and_keeps_siblings_two_and_three_gated() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(1024, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, true, 0, 0, vec![63]);
    let prompt: Vec<i32> = (0..4240).map(|i| (i + 11) % 50).collect();

    let (r1, c1, _rx1) = make_sibling_req(1, prompt.clone(), 2, 1, None);
    let (r2, c2, _rx2) = make_sibling_req(2, prompt.clone(), 2, 2, Some(1));
    let (r3, _, mut rx3) = make_sibling_req(3, prompt.clone(), 2, 3, Some(1));
    let (r4, _, mut rx4) = make_sibling_req(4, prompt, 2, 4, Some(1));
    sched.enqueue(r1);
    sched.enqueue(r2);
    sched.enqueue(r3);
    sched.enqueue(r4);

    // Cancel leader #1 while still in waiting: sibling #2 promotes, #3 & #4 retarget to #2.
    c1.cancel();
    sched.evict_cancelled();
    let waiting_links: Vec<(u64, Option<u64>)> = sched
        .waiting
        .iter()
        .map(|w| (w.req.id, w.req.prefix_leader_id))
        .collect();
    assert_eq!(waiting_links, vec![(2, None), (3, Some(2)), (4, Some(2))]);

    let ScheduledWork::Standard(s1) = sched.schedule_next().unwrap() else {
        panic!("expected promoted leader #2 chunk 1");
    };
    assert_eq!(s1.seqs.len(), 1);
    assert_eq!(s1.seqs[0].seq_id, 2);
    assert_eq!(s1.input.num_tokens, 2048);
    assert_eq!(sched.waiting_count(), 2);
    sched.commit_step(&s1, &[0], &tok);

    // Cancel leader #2 mid-prefill while in running: sibling #3 promotes, #4 retargets to #3.
    c2.cancel();
    sched.evict_cancelled();
    assert_eq!(sched.running_count(), 0);
    let links_after: Vec<(u64, Option<u64>)> = sched
        .waiting
        .iter()
        .map(|w| (w.req.id, w.req.prefix_leader_id))
        .collect();
    assert_eq!(links_after, vec![(3, None), (4, Some(3))]);

    // Promoted leader #3 adopts [0..2048) committed by #2 and finishes [2048..4240); #4 stays gated.
    let ScheduledWork::Standard(s2) = sched.schedule_next().unwrap() else {
        panic!("expected promoted leader #3 chunk");
    };
    assert_eq!(s2.seqs.len(), 1);
    assert_eq!(s2.seqs[0].seq_id, 3);
    assert_eq!(s2.input.positions[0], 2048);
    assert_eq!(s2.input.num_tokens, 2048);
    assert_eq!(sched.waiting_count(), 1);
    sched.commit_step(&s2, &[0], &tok);

    let ScheduledWork::Standard(s3) = sched.schedule_next().unwrap() else {
        panic!("expected promoted leader #3 final chunk");
    };
    assert_eq!(s3.seqs.len(), 1);
    assert_eq!(s3.seqs[0].seq_id, 3);
    assert_eq!(s3.input.num_tokens, 144);
    sched.commit_step(&s3, &[9], &tok);
    assert_eq!(rx3.try_recv().unwrap().cached_tokens, 2048);

    // Now sibling #4 ungates and reuses full [0..4224) prefix!
    let ScheduledWork::Standard(s4) = sched.schedule_next().unwrap() else {
        panic!("expected sibling #4 tail prefill");
    };
    assert_eq!(s4.seqs.len(), 1);
    assert_eq!(s4.seqs[0].seq_id, 4);
    assert_eq!(s4.input.num_tokens, 16);
    sched.commit_step(&s4, &[8], &tok);
    assert_eq!(rx4.try_recv().unwrap().cached_tokens, 4224);
}

#[test]
fn all_four_cancelled_leaks_zero_kv_gdn_mtp_and_detok_state() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(1024, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, true, 3, 8, vec![63])
        .with_hybrid_prefix_cache(17, 8);
    let free_kv = sched.kv_blocks_free();
    let free_gdn = sched.free_gdn_slots.len();
    let free_mtp = sched.free_mtp_slots.len();

    let prompt: Vec<i32> = (0..4240).map(|i| (i + 5) % 50).collect();
    let mut cancels = Vec::new();
    let mut keep = Vec::new();
    for idx in 0..4u64 {
        let id = idx + 1;
        let leader = (idx > 0).then_some(1);
        let (req, c, rx) = make_sibling_req(id, prompt.clone(), 4, 10 + idx, leader);
        sched.enqueue(req);
        cancels.push(c);
        keep.push(rx);
    }

    let ScheduledWork::Standard(s1) = sched.schedule_next().unwrap() else {
        panic!("expected leader chunk 1");
    };
    sched.commit_step(&s1, &[0], &tok);
    assert_eq!(sched.free_gdn_slots.len(), free_gdn - 1);
    assert_eq!(sched.free_mtp_slots.len(), free_mtp - 1);

    for c in &cancels {
        c.cancel();
    }
    sched.evict_cancelled();
    assert_eq!(sched.running_count(), 0);
    assert_eq!(sched.waiting_count(), 0);
    assert_eq!(sched.lane_active_jobs(), 0);
    assert_eq!(sched.kv_blocks_free(), free_kv);
    assert_eq!(sched.free_gdn_slots.len(), free_gdn);
    assert_eq!(sched.free_mtp_slots.len(), free_mtp);
    assert!(sched.detok_states.is_empty());
}

#[test]
fn hybrid_gdn_cold_n4_assigns_distinct_gdn_slots_and_restores_checkpoint_per_follower() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(1024, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(17, 8);

    // 2064 tokens, bs=16 => replay_end = 2048, tail = 16.
    let prompt: Vec<i32> = (0..2064).map(|i| (i + 19) % 50).collect();
    let mut rxs = Vec::new();
    for idx in 0..4u64 {
        let id = idx + 1;
        let leader = (idx > 0).then_some(1);
        let (req, _, rx) = make_sibling_req(id, prompt.clone(), 2, 50 + idx, leader);
        sched.enqueue(req);
        rxs.push(rx);
    }

    // Step 1: ONLY leader (id=1) prefills [0..2048) and saves the GDN checkpoint at 2048.
    let ScheduledWork::Standard(s1) = sched.schedule_next().unwrap() else {
        panic!("expected hybrid leader checkpoint prefill");
    };
    assert_eq!(s1.seqs.len(), 1);
    assert_eq!(s1.seqs[0].seq_id, 1);
    assert_eq!(s1.input.num_tokens, 2048);
    assert_eq!(s1.save_gdn_copies.len(), 1);
    let leader_slot = s1.input.state_slots[0];
    let saved_prefix_slot = s1.save_gdn_copies[0].1;
    assert_eq!(s1.input.reset_state_slots, vec![leader_slot]);
    sched.commit_step(&s1, &[0], &tok);

    // Step 2: all 3 followers ungate and batch [2048..2064) alongside leader #1 with distinct
    // gdn_slots and restore_gdn_copies from saved_prefix_slot.
    let ScheduledWork::Standard(s2) = sched.schedule_next().unwrap() else {
        panic!("expected 4-way hybrid tail prefill");
    };
    assert_eq!(s2.seqs.len(), 4);
    assert_eq!(s2.input.num_tokens, 64);
    assert!(s2.input.reset_state_slots.is_empty());
    assert_eq!(s2.restore_gdn_copies.len(), 3);

    let mut all_slots = s2.input.state_slots.clone();
    all_slots.sort_unstable();
    all_slots.dedup();
    assert_eq!(
        all_slots.len(),
        4,
        "leader and all 3 followers must own distinct GDN slots"
    );

    let mut restore_dsts = Vec::new();
    for &(src, dst) in &s2.restore_gdn_copies {
        assert_eq!(src, saved_prefix_slot);
        assert_ne!(dst, leader_slot);
        restore_dsts.push(dst);
    }
    restore_dsts.sort_unstable();
    restore_dsts.dedup();
    assert_eq!(restore_dsts.len(), 3);

    sched.commit_step(&s2, &[10, 11, 12, 13], &tok);
    assert_eq!(rxs[0].try_recv().unwrap().cached_tokens, 0);
    for rx in &mut rxs[1..] {
        assert_eq!(rx.try_recv().unwrap().cached_tokens, 2048);
    }
}

#[test]
fn cold_n4_on_prefill_lane_excludes_gated_followers_from_burst_and_fails_over_on_lane_cancel() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(2048, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(17, 8)
        .with_prefill_lane(lane_plan());

    // Single cold n=4 (len=4096): gated followers must NOT trigger >= 4 long-burst coalescing;
    // ONLY leader #1 offloads to Prefill Lane while siblings #2..=#4 stay gated in waiting.
    let prompt1: Vec<i32> = (0..4096).map(|i| i % 50).collect();
    let mut rxs = Vec::new();
    for idx in 0..4u64 {
        let id = idx + 1;
        let leader = (idx > 0).then_some(1);
        let (req, _, rx) = make_sibling_req(id, prompt1.clone(), 1, 300 + idx, leader);
        sched.enqueue(req);
        rxs.push(rx);
    }
    assert_eq!(sched.try_admit_to_lane(), 1);
    assert_eq!(sched.lane_active_jobs(), 1);
    assert_eq!(sched.waiting_count(), 3);

    while let Some(task) = sched.next_lane_chunk(PrefillLaneTier::Full) {
        if sched.complete_lane_chunk(task.req_id, task.next_computed_tokens) {
            break;
        }
    }
    assert_eq!(sched.lane_active_jobs(), 0);
    assert_eq!(sched.running_count(), 1);
    // Followers now hit warm [0..4080) (16 tokens left < min_prompt_tokens) -> skip lane!
    assert_eq!(sched.try_admit_to_lane(), 0);
    let ScheduledWork::Standard(tail) = sched.schedule_next().unwrap() else {
        panic!("expected 4-way Main Path tail handoff");
    };
    assert_eq!(tail.seqs.len(), 4);
    assert_eq!(tail.input.num_tokens, 64);
    assert_eq!(tail.restore_gdn_copies.len(), 3);
    sched.commit_step(&tail, &[1, 2, 3, 4], &tok);
    assert_eq!(sched.running_count(), 0);
    assert_eq!(rxs[0].try_recv().unwrap().cached_tokens, 0);
    for rx in &mut rxs[1..] {
        assert_eq!(rx.try_recv().unwrap().cached_tokens, 4080);
    }

    // Cancelling a lane-resident leader promotes sibling 1 and keeps siblings 2..3 gated.
    let prompt2: Vec<i32> = (0..4096).map(|i| (i + 23) % 50).collect();
    let (r21, c21, _rx21) = make_sibling_req(21, prompt2.clone(), 1, 1, None);
    let (r22, _, _rx22) = make_sibling_req(22, prompt2.clone(), 1, 2, Some(21));
    let (r23, _, _rx23) = make_sibling_req(23, prompt2.clone(), 1, 3, Some(21));
    let (r24, _, _rx24) = make_sibling_req(24, prompt2, 1, 4, Some(21));
    sched.enqueue(r21);
    sched.enqueue(r22);
    sched.enqueue(r23);
    sched.enqueue(r24);
    assert_eq!(sched.try_admit_to_lane(), 1);
    c21.cancel();
    assert_eq!(sched.cancel_idle_lane_jobs(), 1);
    let links: Vec<(u64, Option<u64>)> = sched
        .waiting
        .iter()
        .map(|w| (w.req.id, w.req.prefix_leader_id))
        .collect();
    assert_eq!(links, vec![(22, None), (23, Some(22)), (24, Some(22))]);
    assert_eq!(sched.try_admit_to_lane(), 1);
    assert_eq!(sched.lane_active_jobs(), 1);
    assert_eq!(sched.waiting_count(), 2);
}

fn run_budget_prompt(
    sched: &mut ContinuousScheduler,
    id: u64,
    prompt: Vec<i32>,
    session_id: Option<u64>,
    tok: &Tokenizer,
) -> usize {
    let (tx, mut rx) = mpsc::unbounded_channel();
    sched.enqueue(GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens: 1,
            session_id,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        priority: 0,
        cancel: CancellationToken::new(),
        tx,
    });
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        let sampled = vec![7i32; step.seqs.len()];
        sched.commit_step(&step, &sampled, tok);
    }
    let mut cached = 0usize;
    while let Ok(out) = rx.try_recv() {
        cached = out.cached_tokens;
    }
    cached
}

fn make_budget_sched(max_concurrency: usize, prefix_gdn_slots: usize) -> ContinuousScheduler {
    let kv = PagedKvPool::new(8192, 16, true);
    ContinuousScheduler::new(kv, 16, max_concurrency, 1024, 33_280, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(16, prefix_gdn_slots)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(super::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        )
}

fn make_doc(seed: usize, len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| (((i.wrapping_mul(31) ^ seed.wrapping_mul(997)) % 59) + 1) as i32)
        .collect()
}

#[test]
fn rsi0081_low_concurrency_tight_pool_retains_8192_mid_edit_and_multi_doc_endpoints() {
    let tok = dummy_tokenizer();
    let ledger_orig = make_doc(11, 15_638);
    let mut ledger_upd = ledger_orig.clone();
    for tok_val in &mut ledger_upd[9199..] {
        *tok_val = ((*tok_val + 7) % 59) + 1;
    }
    let ctrl_full = make_doc(29, 15_638);
    let ctrl_prefix = ctrl_full[..8193].to_vec();

    for (max_conc, cap) in [(1, 5), (2, 5), (3, 4), (4, 4), (3, 5), (4, 5)] {
        let mut sched = make_budget_sched(max_conc, cap);
        assert_eq!(
            run_budget_prompt(&mut sched, 1, ledger_orig.clone(), None, &tok),
            0
        );
        assert_eq!(
            run_budget_prompt(&mut sched, 2, ledger_upd.clone(), None, &tok),
            8192,
            "max_conc={max_conc} cap={cap} must hit 8192 on mid-edit at 9199"
        );
        assert_eq!(
            run_budget_prompt(&mut sched, 3, ledger_upd.clone(), None, &tok),
            15_632,
            "max_conc={max_conc} cap={cap} must hit full 15632 replay"
        );
        assert_eq!(
            run_budget_prompt(&mut sched, 4, ctrl_prefix.clone(), None, &tok),
            0
        );
        assert_eq!(
            run_budget_prompt(&mut sched, 5, ctrl_full.clone(), None, &tok),
            8192,
            "max_conc={max_conc} cap={cap} explicit endpoint must still hit 8192"
        );
        let hc = sched.hybrid_cache.as_ref().unwrap();
        assert_eq!(hc.len() + hc.free_gdn_slots(), cap);
    }

    let mut sched = make_budget_sched(1, 5);
    let docs: Vec<Vec<i32>> = (1..=5).map(|s| make_doc(100 + s, 15_638)).collect();
    for (i, d) in docs.iter().enumerate() {
        assert_eq!(
            run_budget_prompt(&mut sched, (i + 1) as u64, d.clone(), None, &tok),
            0
        );
    }
    {
        let hc = sched.hybrid_cache.as_ref().unwrap();
        assert_eq!(hc.endpoint_count(), 5);
        assert_eq!(hc.periodic_count(), 0);
        assert_eq!(hc.len() + hc.free_gdn_slots(), 5);
    }
    assert_eq!(
        run_budget_prompt(&mut sched, 10, docs[0].clone(), None, &tok),
        15_632
    );
}

#[test]
fn rsi0081_single_idle_document_always_plans_periodic_checkpoint_when_cap_ge_2() {
    for cap in [2usize, 3, 4, 5, 6, 7, 8, 12, 16, 17, 44, 64] {
        for max_conc in [1usize, 2, 3, 4, 8, 16] {
            let sched = make_budget_sched(max_conc, cap);
            let (targets, periodic, _) = sched.plan_hybrid_checkpoints(15_638, 16, 0, &[]);
            assert!(
                periodic.contains(&8192) && targets.contains(&15_632),
                "single idle doc cap={cap} max_conc={max_conc} lost periodic 8192: targets={targets:?} periodic={periodic:?}"
            );
        }
    }
}

#[test]
fn session_id_soft_protection_demotes_stale_session_turns_and_preserves_latest_two() {
    let tok = dummy_tokenizer();
    let kv = PagedKvPool::new(4096, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 8, 2, 1024, 16_384, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(8, 6)
        .with_sparse_checkpoint_policy(SparseCheckpointPolicy::sparse_default());

    let sid = Some(0xCAFE_BABE_u64);
    // Three independent turns under the same `session_id`: turns 2 and 3 stay active endpoints
    // while turn 1 (>2 turns old) is automatically demoted to Superseded for first eviction.
    let t1 = make_doc(1, 64);
    let t2 = make_doc(2, 64);
    let t3 = make_doc(3, 64);
    assert_eq!(run_budget_prompt(&mut sched, 1, t1.clone(), sid, &tok), 0);
    assert_eq!(run_budget_prompt(&mut sched, 2, t2.clone(), sid, &tok), 0);
    assert_eq!(run_budget_prompt(&mut sched, 3, t3.clone(), sid, &tok), 0);
    let tiers = sched.hybrid_cache_tier_metrics().unwrap();
    assert_eq!(
        tiers.superseded_count, 1,
        "oldest turn beyond 2-turn session window must be demoted to Superseded (tiers={tiers:?})"
    );
    assert_eq!(tiers.endpoint_count, 2);
}
