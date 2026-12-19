// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Unit tests for Symmetric Main-Path -> Mini-PD Prefill Lane Demotion (`RSI-0071`/`RSI-0084`).

use onecat_kv::PagedKvPool;
use onecat_plan::{PrefillLanePlan, PrefillLaneTier};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};

const GIB: u64 = 1024 * 1024 * 1024;

fn test_tokenizer() -> Tokenizer {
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
    max_tokens: usize,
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

fn lane_plan_4k() -> PrefillLanePlan {
    let mut plan = PrefillLanePlan::resolve(80, 7, 0, 20 * GIB, 4, true, 8, true);
    plan.chunk_full = 4096;
    plan.chunk_restricted = 512;
    plan
}

#[test]
fn rsi0071_c4_long_burst_demotes_remaining_prefills_on_first_decode_and_batches_tail_3() {
    let tok = test_tokenizer();
    let kv = PagedKvPool::new(8192, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 4096, 65_536, false, 0, 0, vec![63])
        .with_prefill_lane(lane_plan_4k());
    let mut _keep = Vec::new();

    for id in 1..=4u64 {
        let (req, rx) = make_req(id, vec![(id as i32) + 1; 16_384], 4);
        sched.enqueue(req);
        _keep.push(rx);
    }
    assert_eq!(sched.try_admit_to_lane(), 0);
    assert!(!sched.has_demotable_long_prefill());

    for _ in 0..4 {
        let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
            panic!("expected prefill step");
        };
        assert!(!step.input.is_pure_decode);
        let sampled = vec![7i32; step.seqs.len()];
        sched.commit_step(&step, &sampled, &tok);
    }

    assert!(sched.has_demotable_long_prefill());
    assert_eq!(sched.demote_running_long_prefills_to_lane(), 3);
    assert_eq!(sched.running_count(), 1);
    assert_eq!(sched.lane_active_jobs(), 3);

    for _ in 0..3 {
        let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
            panic!("expected pure decode step");
        };
        assert!(step.input.is_pure_decode);
        assert_eq!(step.seqs.len(), 1);
        let sampled = vec![7i32; step.seqs.len()];
        sched.commit_step(&step, &sampled, &tok);
    }
    assert_eq!(sched.running_count(), 0);
    assert_eq!(sched.lane_active_jobs(), 3);

    while let Some(task) = sched.next_lane_chunk(PrefillLaneTier::Full) {
        let _ = sched.complete_lane_chunk(task.req_id, task.next_computed_tokens);
    }
    assert_eq!(sched.lane_active_jobs(), 0);
    assert_eq!(sched.running_count(), 3);
    let ScheduledWork::Standard(handoff) = sched.schedule_next().unwrap() else {
        panic!("expected 3-seq 1-token handoff prefill");
    };
    assert_eq!(handoff.seqs.len(), 3);
    sched.commit_step(&handoff, &[7, 7, 7], &tok);

    let ScheduledWork::Standard(dec3) = sched.schedule_next().unwrap() else {
        panic!("expected B=3 pure decode batch");
    };
    assert!(dec3.input.is_pure_decode);
    assert_eq!(dec3.seqs.len(), 3);
}

#[test]
fn rsi0021_c8_4096_demotes_to_minipd_coalesces_tail_wave_and_flushes_on_short_or_cancel() {
    let tok = test_tokenizer();
    let kv = PagedKvPool::new(4096, 16, false);
    let mut plan = lane_plan_4k();
    plan.max_concurrent_jobs = 8;
    plan.chunk_restricted = 2048;
    let mut sched = ContinuousScheduler::new(kv, 32, 16, 4096, 16_384, false, 0, 0, vec![63])
        .with_prefill_lane(plan);
    let mut _keep = Vec::new();

    for id in 1..=8u64 {
        let (req, rx) = make_req(id, vec![(id as i32) + 1; 4096], 3);
        sched.enqueue(req);
        _keep.push(rx);
    }
    assert_eq!(sched.try_admit_to_lane(), 0);
    let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
        panic!("expected prefill step");
    };
    sched.commit_step(&step, &[7; 1], &tok);

    assert!(sched.has_demotable_long_prefill());
    assert_eq!(sched.demote_running_long_prefills_to_lane(), 7);
    assert_eq!(sched.running_count(), 1);
    assert_eq!(sched.lane_active_jobs(), 7);

    let c1 = sched.next_lane_chunk(PrefillLaneTier::Restricted).unwrap();
    assert_eq!(c1.req_id, 2);
    assert_eq!(c1.input.step.num_tokens, 2048);
    assert!(!sched.complete_lane_chunk(c1.req_id, c1.next_computed_tokens));

    for _ in 0..2 {
        let ScheduledWork::Standard(dec) = sched.schedule_next().unwrap() else {
            panic!("expected pure decode step");
        };
        assert!(dec.input.is_pure_decode);
        assert_eq!(dec.seqs.len(), 1);
        sched.commit_step(&dec, &[7], &tok);
    }
    assert_eq!(sched.running_count(), 0);
    assert_eq!(sched.try_admit_to_lane(), 0);
    assert_eq!(sched.lane_active_jobs(), 7);

    for expected_id in 2..=7u64 {
        let task = sched.next_lane_chunk(PrefillLaneTier::Full).unwrap();
        assert_eq!(task.req_id, expected_id);
        assert!(!sched.complete_lane_chunk(task.req_id, task.next_computed_tokens));
        assert_eq!(sched.running_count(), 0);
    }
    let (late_req, late_rx) = make_req(99, vec![9; 4096], 2);
    _keep.push(late_rx);
    sched.enqueue(late_req);
    assert_eq!(sched.try_admit_to_lane(), 0);

    let last = sched.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    assert_eq!(last.req_id, 8);
    assert!(sched.complete_lane_chunk(last.req_id, last.next_computed_tokens));
    assert_eq!(sched.lane_active_jobs(), 0);
    assert_eq!(sched.running_count(), 7);

    let kv2 = PagedKvPool::new(2048, 16, false);
    let mut sched2 = ContinuousScheduler::new(kv2, 16, 8, 4096, 16_384, false, 0, 0, vec![63])
        .with_prefill_lane(lane_plan_4k());
    let (r1, rx1) = make_req(1, vec![2; 4096], 2);
    let (r2, rx2) = make_req(2, vec![3; 4096], 2);
    let cancel2 = r2.cancel.clone();
    _keep.push(rx1);
    _keep.push(rx2);
    sched2.enqueue(r1);
    sched2.enqueue(r2);
    assert_eq!(sched2.try_admit_to_lane(), 2);
    let t1 = sched2.next_lane_chunk(PrefillLaneTier::Full).unwrap();
    assert!(!sched2.complete_lane_chunk(t1.req_id, t1.next_computed_tokens));
    assert_eq!(sched2.running_count(), 0);
    cancel2.cancel();
    assert_eq!(sched2.cancel_idle_lane_jobs(), 1);
    assert_eq!(sched2.flush_ready_lane_jobs_if_needed(), 1);
    assert_eq!(sched2.running_count(), 1);
    assert_eq!(sched2.lane_active_jobs(), 0);
}

#[test]
fn rsi0071_c6_overflow_holds_long_waiting_while_admitting_short_prompts_immediately() {
    let tok = test_tokenizer();
    let kv = PagedKvPool::new(16_384, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 4096, 65_536, false, 0, 0, vec![63])
        .with_prefill_lane(lane_plan_4k());
    let mut _keep = Vec::new();

    for id in 1..=6u64 {
        let (req, rx) = make_req(id, vec![(id as i32) + 1; 16_384], 4);
        sched.enqueue(req);
        _keep.push(rx);
    }
    assert_eq!(sched.try_admit_to_lane(), 0);
    for _ in 0..4 {
        let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
            panic!("expected prefill step");
        };
        let sampled = vec![7i32; step.seqs.len()];
        sched.commit_step(&step, &sampled, &tok);
    }

    assert_eq!(sched.demote_running_long_prefills_to_lane(), 4);
    assert_eq!(sched.running_count(), 1);
    assert_eq!(sched.lane_active_jobs(), 4);
    assert_eq!(sched.waiting_count(), 1);

    let (short_req, short_rx) = make_req(99, vec![5; 128], 2);
    sched.enqueue(short_req);
    _keep.push(short_rx);
    assert!(sched.has_waiting_short_prompt());
    let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
        panic!("expected short prompt prefill on Main Path");
    };
    assert_eq!(step.seqs.len(), 1);
    assert_eq!(step.seqs[0].seq_id, 99);
    assert_eq!(sched.waiting_count(), 1);
}

#[test]
fn rsi0071_tight_kv_never_starves_active_decoder_during_demotion() {
    let tok = test_tokenizer();
    let kv = PagedKvPool::new(1100, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 16, 4, 4096, 32_768, false, 0, 0, vec![63])
        .with_prefill_lane(lane_plan_4k());
    let mut _keep = Vec::new();

    for id in 1..=2u64 {
        let (req, rx) = make_req(id, vec![(id as i32) + 1; 16_384], 4);
        sched.enqueue(req);
        _keep.push(rx);
    }
    for _ in 0..4 {
        let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
            panic!("expected prefill step");
        };
        let sampled = vec![7i32; step.seqs.len()];
        sched.commit_step(&step, &sampled, &tok);
    }
    assert_eq!(sched.demote_running_long_prefills_to_lane(), 0);
    assert_eq!(sched.lane_active_jobs(), 0);
}

#[test]
fn rsi0084_c4_demotion_does_not_double_count_self_pending_kv_blocks() {
    let tok = test_tokenizer();
    let kv = PagedKvPool::new(5108, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 4096, 65_536, false, 0, 0, vec![63])
        .with_prefill_lane(lane_plan_4k());
    let mut _keep = Vec::new();

    for id in 1..=4u64 {
        let (req, rx) = make_req(id, vec![(id as i32) + 1; 16_384], 4);
        sched.enqueue(req);
        _keep.push(rx);
    }
    assert_eq!(sched.try_admit_to_lane(), 0);

    for _ in 0..4 {
        let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
            panic!("expected prefill step");
        };
        let sampled = vec![7i32; step.seqs.len()];
        sched.commit_step(&step, &sampled, &tok);
    }

    assert_eq!(sched.demote_running_long_prefills_to_lane(), 3);
    assert_eq!(sched.running_count(), 1);
    assert_eq!(sched.lane_active_jobs(), 3);
    assert!(sched.kv_blocks_free() >= 1000);
}

#[test]
fn rsi0084_next_lane_chunk_requeues_job_with_missing_kv_instead_of_livelocking() {
    let kv = PagedKvPool::new(4096, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 4096, 65_536, false, 0, 0, vec![63])
        .with_prefill_lane(lane_plan_4k());
    let (req1, _rx1) = make_req(11, vec![3; 16_384], 2);
    let (req2, _rx2) = make_req(12, vec![4; 16_384], 2);
    sched.enqueue(req1);
    sched.enqueue(req2);
    assert_eq!(sched.try_admit_to_lane(), 2);

    sched.kv_pool.free_sequence(11);

    let task = sched
        .next_lane_chunk(PrefillLaneTier::Full)
        .expect("healthy seq 12 should still be dispatched");
    assert_eq!(task.req_id, 12);
    assert_eq!(sched.lane_active_jobs(), 1);
    assert_eq!(sched.waiting_count(), 1);
    assert!(sched.has_work());
}
