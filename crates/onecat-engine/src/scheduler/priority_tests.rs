// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Scheduler-level tests for `--schedule-policy priority` arrival-order
// preservation, Prefill Lane precedence, tight-budget prefill ordering, and prefill-path
// preemption victim selection.

use onecat_kv::PagedKvPool;
use onecat_plan::PrefillLanePlan;
use tokio::sync::mpsc;

use super::*;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

const GIB: u64 = 1024 * 1024 * 1024;

/// Builds a request carrying an explicit scheduler `priority`; the caller must keep the
/// returned receiver alive so `admit_waiting()` does not treat the closed channel as cancelled.
fn make_priority_req(
    id: u64,
    priority: i32,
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
                max_tokens,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            priority,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

fn lane_plan_single_job() -> PrefillLanePlan {
    let mut plan = PrefillLanePlan::resolve(80, 7, 0, 8 * GIB, 4, true, 8, true);
    plan.max_concurrent_jobs = 1;
    plan
}

/// Breakage proof: reverting `arrival_cycle` carry-through in `preempt_running_at`
/// (fresh enqueue cycle on requeue) makes the second selection pick seq 2 instead.
#[test]
fn priority_preempted_request_is_readmitted_before_same_priority_latecomer() {
    let kv = PagedKvPool::new(64, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 8, 1, 1024, 2048, false, 0, 0, vec![63])
        .with_schedule_policy(SchedulePolicy::Priority);
    let (req_a, _rx_a) = make_priority_req(1, 0, vec![7; 64], 4);
    sched.enqueue(req_a);
    let (req_b, _rx_b) = make_priority_req(2, 0, vec![8; 64], 4);
    sched.enqueue(req_b);
    let Some(ScheduledWork::Standard(step_a)) = sched.schedule_next() else {
        panic!("expected seq 1 prefill");
    };
    assert_eq!(step_a.seqs[0].seq_id, 1);
    // KV pressure forces the sole running sequence back into `waiting`.
    sched.preempt_running_at(0);
    assert_eq!(sched.waiting_count(), 2);
    // Re-admission must select seq 1 again: equal priority keeps the original arrival
    // order (`arrival_cycle`), so the preempted request never falls to the same-level tail.
    let Some(ScheduledWork::Standard(step_b)) = sched.schedule_next() else {
        panic!("expected re-admission step");
    };
    assert_eq!(
        step_b.seqs[0].seq_id, 1,
        "preempted seq 1 must be re-admitted ahead of same-priority seq 2"
    );
}

/// Breakage proof: scanning `waiting` in vec order (ignoring priority) admits the
/// earlier-arrived seq 2 instead of the higher-precedence seq 3.
#[test]
fn priority_prefill_lane_admits_highest_priority_long_prompt() {
    let kv = PagedKvPool::new(512, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 16, 8, 2048, 8192, false, 0, 0, vec![63])
        .with_schedule_policy(SchedulePolicy::Priority)
        .with_prefill_lane(lane_plan_single_job());
    // Arrival order: short(p0, 512), low(p9, 2048), high(p0, 2048). The short prompt stays
    // on the Main Path; among lane candidates the (priority, arrival_cycle) minimum is the
    // last-arrived seq 3, which must win the single lane slot over the earlier seq 2.
    let (short_req, _rx_s) = make_priority_req(1, 0, vec![1; 512], 4);
    sched.enqueue(short_req);
    let (low_req, _rx_l) = make_priority_req(2, 9, vec![2; 2048], 4);
    sched.enqueue(low_req);
    let (high_req, _rx_h) = make_priority_req(3, 0, vec![3; 2048], 4);
    sched.enqueue(high_req);

    assert_eq!(sched.try_admit_to_lane(), 1);
    assert_eq!(sched.lane_active_jobs(), 1);
    assert_eq!(
        sched.lane.jobs[0].req.id, 3,
        "priority lane must admit the (priority, arrival_cycle)-first long prompt (seq 3)"
    );
    assert_eq!(sched.waiting_count(), 2);
}

/// Breakage proof: forcing `batch.rs`'s priority branch to `if false` falls back to FIFO
/// prefill ordering, giving the tight budget to seq 1 (priority=9) instead.
#[test]
fn priority_prefill_step_gives_tight_budget_to_smallest_priority_value() {
    let kv = PagedKvPool::new(256, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 8, 2, 4096, 8192, false, 0, 0, vec![63])
        .with_schedule_policy(SchedulePolicy::Priority);
    // Admit seq 1 (priority=9) first so the running vec order is the reverse of the
    // priority order, then admit seq 2 (priority=0) behind it.
    let (req_a, _rx_a) = make_priority_req(1, 9, vec![7; 128], 4);
    sched.enqueue(req_a);
    sched.admit_waiting();
    let (req_b, _rx_b) = make_priority_req(2, 0, vec![8; 128], 4);
    sched.enqueue(req_b);
    sched.admit_waiting();
    assert_eq!(sched.running_count(), 2);
    // Budget fits exactly one 128-token prompt: the smaller priority value must win it.
    let Some(step) = sched.build_prefill_step(128) else {
        panic!("expected a prefill step");
    };
    assert_eq!(step.seqs.len(), 1);
    assert_eq!(
        step.seqs[0].seq_id, 2,
        "priority=0 must receive the tight prefill budget before priority=9"
    );
}

/// Breakage proof: a last-index (non-priority) victim pick preempts seq 2 first, its
/// 0 allocated blocks free nothing, and the loop then fails the sole remaining sequence
/// instead of scheduling seq 2.
#[test]
fn priority_prefill_path_preempts_largest_priority_value_to_free_kv() {
    let kv = PagedKvPool::new(10, 16, false);
    let mut sched = ContinuousScheduler::new(kv, 8, 2, 32, 256, false, 0, 0, vec![63])
        .with_schedule_policy(SchedulePolicy::Priority);
    // Seq 1 (priority=9, 64 tokens) enters `running` first and pre-fills one 32-token
    // chunk (2 blocks allocated); seq 2 (priority=0) is admitted behind it, so the running
    // vec order is the reverse of the priority order.
    let (req_victim, _rx_1) = make_priority_req(1, 9, vec![1; 64], 4);
    sched.enqueue(req_victim);
    sched.admit_waiting();
    let Some(first_chunk) = sched.build_prefill_step(32) else {
        panic!("expected seq 1 chunk");
    };
    assert_eq!(first_chunk.seqs[0].seq_id, 1);
    // Mirror the engine's commit: advance the committed prefill progress so seq 1's next
    // chunk genuinely requires two NEW blocks.
    if let Some(seq) = sched.running.iter_mut().find(|s| s.req.id == 1) {
        seq.prompt_processed += first_chunk.seqs[0].chunk_tokens;
    }
    let (req_survivor, _rx_2) = make_priority_req(2, 0, vec![2; 64], 4);
    sched.enqueue(req_survivor);
    sched.admit_waiting();
    assert_eq!(sched.running_count(), 2);
    // An external allocation drains the pool so NO prefilling sequence's next 32-token
    // chunk fits; the prefill-path pressure loop must then sacrifice the largest priority
    // value (seq 1, which holds 2 allocated blocks) so seq 2 can prefill.
    assert!(sched.kv_pool.register_sequence(999, &[], false).is_ok());
    assert!(sched.kv_pool.append_slots(999, 112).is_ok());
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("expected prefill step after priority preemption");
    };
    assert_eq!(step.seqs.len(), 1);
    assert_eq!(
        step.seqs[0].seq_id, 2,
        "prefill-path preemption must sacrifice the largest priority value (seq 1)"
    );
    assert_eq!(sched.waiting_count(), 1);
    assert_eq!(sched.waiting[0].req.id, 1);
}
