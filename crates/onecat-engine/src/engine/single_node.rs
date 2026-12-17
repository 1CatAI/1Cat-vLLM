// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Single-Node TP1/TP2/TP4 CPU-GPU Async Overlap Coordinator Loop & Sleep/Wake.
//
// Overlaps Step N-1 CPU detokenization, SSE emission, non-zero TP rank ack draining,
// MtpSync ack draining, throttled stats publishing, and lock-free incoming request intake
// concurrently with GPU execution of Step N, while coordinating lockstep Sleep/Wake VRAM release
// and isolated GPU hidden-state embedding extraction.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc as std_mpsc};
use std::time::{Duration, Instant};

use anyhow::Result;
use onecat_models::MtpSyncInput;
use parking_lot::Mutex;
use tokenizers::Tokenizer;

use crate::scheduler::{ContinuousScheduler, DeferredToken, ScheduledWork};

use super::lane_boot::{
    CapturedGraphTracker, LanePumpCtx, LanePumpOpts, prepare_main_dispatch_stream,
    pump_prefill_lane,
};
use super::lane_controller::{MainStreamDirty, MainStreamSlot, MiniPdController};
use super::lane_worker::LaneWorkerPool;
use super::single_node_control::{
    CoordinatorExitGuard, PendingAck, PendingControls, absorb_awake_controls, drain_pending_acks,
    process_awake_controls, recv_rank0_tokens, requeue_unexecuted_step_ops, run_sleeping_iteration,
};
use super::single_node_dispatch::{
    DispatchOpts, InFlightWork, LookaheadCtx, RoundWakePacer, broadcast_cmd, commit_standard_step,
    dispatch_work, plan_lookahead, recv_rank0_mtp_round_paced, recv_rank0_tokens_with_adoption,
};
use super::types::{
    BtRecyclePool, LoopMetrics, SchedulerRebuildConfig, SharedState, WorkerCmd, WorkerResult,
    drain_incoming_fast, reject_incoming_fast,
};

const STATS_PUBLISH_INTERVAL: Duration = Duration::from_millis(50);

#[allow(clippy::too_many_arguments)]
pub(super) fn coordinator_loop(
    mut scheduler: ContinuousScheduler,
    sched_cfg: SchedulerRebuildConfig,
    shared: Arc<SharedState>,
    tokenizer: Arc<Tokenizer>,
    worker_txs: Vec<std_mpsc::Sender<WorkerCmd>>,
    worker_done_rxs: Vec<std_mpsc::Receiver<Result<WorkerResult>>>,
    mut graph_buckets: Vec<usize>,
    mut mtp_graph_buckets: Vec<usize>,
    mut mtp_steps: usize,
    mut graph_max_kv_len: i32,
    mut lane_pool: Option<LaneWorkerPool>,
) {
    let exit_guard = CoordinatorExitGuard::new(&shared);
    if worker_done_rxs.is_empty() {
        scheduler.abort_all_requests();
        return;
    }
    if let Some(ref pool) = lane_pool {
        pool.attach_wake(Arc::clone(&shared));
    }

    let mut metrics = LoopMetrics::new();
    let mut pending_acks: VecDeque<PendingAck> = VecDeque::new();
    let mut pending_emissions: Vec<DeferredToken> = Vec::new();
    let mut seq_generated: HashMap<u64, usize> = HashMap::new();
    let mut inflight: Option<InFlightWork> = None;
    let mut pending_controls = PendingControls::default();
    let mut is_sleeping = false;
    let mut main_dirty = MainStreamDirty::default();
    let mut mini_pd_ctrl = MiniPdController::new(lane_pool.as_ref().map(LaneWorkerPool::plan));
    let mut captured_graphs = CapturedGraphTracker::default();
    let mut fatal_exit = false;
    let world_size = worker_done_rxs.len();
    let mut mtp_pacer = RoundWakePacer::default();
    let bt_recycle: BtRecyclePool = Arc::new(Mutex::new(Vec::with_capacity(4)));
    let mut deferred_mtp_sync: Option<(Arc<MtpSyncInput>, MainStreamSlot)> = None;

    macro_rules! flush_deferred_sync {
        () => {{
            if let Some((sync_arc, sync_slot)) = deferred_mtp_sync.take() {
                if !broadcast_cmd(&worker_txs, "MtpSync", || WorkerCmd::MtpSync {
                    input: Arc::clone(&sync_arc),
                    stream_slot: sync_slot,
                }) {
                    false
                } else {
                    main_dirty.mark(sync_slot);
                    pending_acks.push_back(PendingAck::MtpSyncAll);
                    true
                }
            } else {
                true
            }
        }};
    }

    macro_rules! pump_lane {
        ($admit:expr, $demote:expr, $in_flight_slot:expr, $can_drain:expr) => {{
            let (allow_admit, allow_demote) = ($admit, $demote);
            if lane_pool.is_none()
                || (!lane_pool.as_ref().is_some_and(LaneWorkerPool::is_busy)
                    && !scheduler.has_active_lane_jobs()
                    && (!allow_admit || scheduler.waiting_count() == 0)
                    && (!allow_demote || !scheduler.has_demotable_long_prefill()))
            {
                if !lane_pool.as_ref().is_some_and(LaneWorkerPool::is_busy)
                    && !scheduler.has_active_lane_jobs()
                {
                    mini_pd_ctrl.reset_on_idle();
                }
                metrics.mini_pd = mini_pd_ctrl.telemetry(None, false);
                true
            } else {
                let opts = LanePumpOpts {
                    allow_admit,
                    allow_demote,
                    main_in_flight_slot: $in_flight_slot,
                    can_drain_primary: $can_drain,
                };
                let mut lctx = LanePumpCtx {
                    lane_pool: &mut lane_pool,
                    scheduler: &mut scheduler,
                    metrics: &mut metrics,
                    shared: &shared,
                    worker_txs: &worker_txs,
                    worker_done_rxs: &worker_done_rxs,
                    pending_acks: &mut pending_acks,
                    main_dirty: &mut main_dirty,
                    mini_pd_ctrl: &mut mini_pd_ctrl,
                };
                let ok = pump_prefill_lane(&mut lctx, opts);
                if ok && metrics.dirty {
                    let active_reqs = scheduler
                        .running_count()
                        .saturating_add(scheduler.lane_active_jobs());
                    if active_reqs != metrics.last_published_running
                        || metrics.last_publish.elapsed() >= STATS_PUBLISH_INTERVAL
                    {
                        metrics.publish(&shared, &scheduler, mtp_steps);
                    }
                }
                ok
            }
        }};
    }

    macro_rules! dispatch_next {
        ($work:expr) => {{
            let is_mtp = matches!(&$work, ScheduledWork::MtpRound(_));
            if !is_mtp && !flush_deferred_sync!() {
                false
            } else {
                let prev_sync = if is_mtp {
                    deferred_mtp_sync.take().map(|(s, _)| s)
                } else {
                    None
                };
                let needs_excl = captured_graphs.needs_exclusive_primary(
                    &$work,
                    &graph_buckets,
                    &mtp_graph_buckets,
                    graph_max_kv_len,
                );
                let stream_slot = prepare_main_dispatch_stream(
                    &mut lane_pool,
                    &mut scheduler,
                    &mut metrics,
                    &shared,
                    &mini_pd_ctrl,
                    needs_excl,
                );
                let ctrl = pending_controls.sleep.is_some() || !pending_controls.embeds.is_empty();
                let la_ctx = LookaheadCtx {
                    sched_cfg: &sched_cfg,
                    scheduler: &scheduler,
                    shared: &shared,
                    seq_generated: &seq_generated,
                    limits: (graph_max_kv_len, mtp_steps, ctrl),
                };
                let is_prefill =
                    matches!(&$work, ScheduledWork::Standard(s) if !s.input.is_pure_decode);
                inflight = dispatch_work(
                    $work,
                    &worker_txs,
                    &graph_buckets,
                    &mtp_graph_buckets,
                    &la_ctx,
                    DispatchOpts {
                        stream_slot,
                        prev_sync,
                        bt_recycle: is_mtp.then(|| Arc::clone(&bt_recycle)),
                    },
                );
                if let Some(ref inf) = inflight {
                    main_dirty.mark(inf.stream_slot);
                    if is_prefill || metrics.last_published_running == 0 {
                        metrics.publish(&shared, &scheduler, mtp_steps);
                    }
                    true
                } else {
                    false
                }
            }
        }};
    }

    loop {
        let Some(mut cur) = inflight.take() else {
            mtp_pacer.reset();
            if !flush_deferred_sync!() {
                fatal_exit = true;
                break;
            }
            if !pending_emissions.is_empty() {
                scheduler.flush_emissions(std::mem::take(&mut pending_emissions), &tokenizer);
            }
            if !pending_acks.is_empty() && !drain_pending_acks(&worker_done_rxs, &mut pending_acks)
            {
                fatal_exit = true;
                break;
            }

            scheduler.retire_sync_sample();
            if is_sleeping {
                if !run_sleeping_iteration(
                    &shared,
                    &sched_cfg,
                    &mut scheduler,
                    &mut lane_pool,
                    &worker_txs,
                    &worker_done_rxs,
                    &mut graph_buckets,
                    &mut mtp_graph_buckets,
                    &mut mtp_steps,
                    &mut graph_max_kv_len,
                    &mut seq_generated,
                    &mut metrics,
                    &mut is_sleeping,
                ) {
                    break;
                }
                if !is_sleeping {
                    main_dirty.clear();
                    captured_graphs.reset();
                }
                continue;
            }

            let awake = pending_controls.sleep.is_none();
            if !pump_lane!(awake, awake, None, true) {
                fatal_exit = true;
                break;
            }
            if process_awake_controls(
                &shared,
                &sched_cfg,
                &mut scheduler,
                &mut lane_pool,
                &mut pending_controls,
                &worker_txs,
                &worker_done_rxs,
                &mut metrics,
                mtp_steps,
                &mut is_sleeping,
            ) {
                continue;
            }

            if !scheduler.has_work() {
                if metrics.dirty {
                    metrics.publish(&shared, &scheduler, mtp_steps);
                }
                let mut inc = shared.incoming.lock();
                shared.has_incoming.store(false, Ordering::Release);
                shared.incoming_reqs.store(0, Ordering::Release);
                if inc.is_empty() && !scheduler.has_work() {
                    if shared.shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    if shared.has_control.load(Ordering::Acquire)
                        || (!pending_controls.embeds.is_empty()
                            && !scheduler.has_active_lane_jobs())
                        || lane_pool
                            .as_ref()
                            .is_some_and(LaneWorkerPool::has_ready_chunk)
                    {
                        continue;
                    }
                    let wait_ms = if lane_pool.as_ref().is_some_and(LaneWorkerPool::is_busy) {
                        2
                    } else {
                        5
                    };
                    shared
                        .wake
                        .wait_for(&mut inc, Duration::from_millis(wait_ms));
                    shared.has_incoming.store(false, Ordering::Release);
                    shared.incoming_reqs.store(0, Ordering::Release);
                    if shared.shutdown.load(Ordering::Acquire) && inc.is_empty() {
                        break;
                    }
                }
                if shared.sleeping.load(Ordering::Acquire) {
                    inc.clear();
                } else {
                    for req in inc.drain(..) {
                        scheduler.enqueue(req);
                    }
                }
            } else if pending_controls.sleep.is_none() {
                drain_incoming_fast(&shared, &mut scheduler);
            }

            if shared.shutdown.load(Ordering::Acquire) {
                break;
            }
            let awake = pending_controls.sleep.is_none();
            if !pump_lane!(awake, awake, None, true) {
                fatal_exit = true;
                break;
            }
            if (shared.has_control.load(Ordering::Acquire) || !pending_controls.embeds.is_empty())
                && !scheduler.has_work()
            {
                continue;
            }

            if let Some(buf) = bt_recycle.lock().pop() {
                scheduler.recycle_mtp_block_table(buf);
            }
            let Some(work) = scheduler.schedule_next() else {
                if scheduler.running_count() == 0
                    && scheduler.waiting_count() > 0
                    && !scheduler.has_active_lane_jobs()
                {
                    let rejected = scheduler.reject_unadmittable_waiting();
                    if rejected > 0 {
                        metrics.dirty = true;
                    }
                }
                if metrics.dirty {
                    metrics.publish(&shared, &scheduler, mtp_steps);
                }
                continue;
            };
            if !dispatch_next!(work) {
                fatal_exit = true;
                break;
            }
            continue;
        };

        // Phase B (CPU-GPU Async Overlap)
        if !pending_emissions.is_empty() {
            scheduler.flush_emissions(std::mem::take(&mut pending_emissions), &tokenizer);
        }
        let drained_mtp_sync = pending_acks.contains(&PendingAck::MtpSyncAll);
        if !pending_acks.is_empty() && !drain_pending_acks(&worker_done_rxs, &mut pending_acks) {
            fatal_exit = true;
            break;
        }
        scheduler.retire_sync_sample();
        if drained_mtp_sync {
            cur.started_at = Instant::now();
        }
        if metrics.dirty && metrics.last_publish.elapsed() >= STATS_PUBLISH_INTERVAL {
            metrics.publish(&shared, &scheduler, mtp_steps);
        }
        absorb_awake_controls(&shared, &mut pending_controls);
        if pending_controls.sleep.is_some() {
            reject_incoming_fast(&shared);
        } else if !cur.lookahead_armed {
            drain_incoming_fast(&shared, &mut scheduler);
        }
        // Never demote `scheduler.running` while `cur` is uncommitted/in-flight on GPU (RSI-0084):
        // removing an in-flight sequence makes `all_step_seqs_cancelled()` falsely abort it,
        // freeing its KV blocks while leaving the orphaned `LaneJob` livelocked in `lane.jobs`.
        if !pump_lane!(
            pending_controls.sleep.is_none() && !cur.lookahead_armed,
            false,
            Some(cur.stream_slot),
            false
        ) {
            fatal_exit = true;
            break;
        }

        // Phase A (Fast Commit & Zero-Bubble OverlapScheduler v2 Continuation / Next-Step Dispatch)
        match cur.work {
            ScheduledWork::Standard(scheduled) => {
                mtp_pacer.reset();
                let Some(reply) = recv_rank0_tokens_with_adoption(
                    &worker_done_rxs[0],
                    &scheduled,
                    cur.cancel_gate_flag.as_ref(),
                    &scheduler,
                    &shared,
                    pending_controls.sleep.is_some(),
                ) else {
                    shared.gpu_step_tokens.store(0, Ordering::Release);
                    fatal_exit = true;
                    break;
                };
                shared.gpu_step_tokens.store(0, Ordering::Release);
                if world_size > 1 {
                    pending_acks.push_back(PendingAck::StandardTail);
                }
                if let Some((sampled_tokens, step_logprobs, lookahead_launched)) = reply {
                    let step_s = cur.started_at.elapsed().as_secs_f64();
                    if mtp_steps == 0 && scheduled.input.is_pure_decode {
                        mini_pd_ctrl.observe_decode_step(
                            cur.stream_slot,
                            scheduled.seqs.len(),
                            step_s * 1_000_000.0,
                        );
                    }
                    commit_standard_step(
                        &mut scheduler,
                        &scheduled,
                        &sampled_tokens,
                        step_logprobs.as_deref(),
                        &tokenizer,
                        (&mut pending_emissions, &mut seq_generated, &mut metrics),
                        step_s,
                    );
                    if lookahead_launched {
                        let prev_b = scheduled.input.num_seqs;
                        let can_cont = !shared.shutdown.load(Ordering::Acquire)
                            && !shared.has_incoming.load(Ordering::Acquire)
                            && !shared.has_control.load(Ordering::Acquire)
                            && pending_controls.sleep.is_none()
                            && pending_controls.embeds.is_empty();
                        match scheduler.schedule_next() {
                            Some(ScheduledWork::Standard(mut sched_n1))
                                if can_cont
                                    && sched_n1.input.is_pure_decode
                                    && sched_n1.hicache_prefetch_ops.is_empty()
                                    && sched_n1.seqs.len() == scheduled.seqs.len()
                                    && sched_n1
                                        .seqs
                                        .iter()
                                        .zip(&scheduled.seqs)
                                        .all(|(a, b)| a.seq_id == b.seq_id) =>
                            {
                                let had_deferred =
                                    requeue_unexecuted_step_ops(&mut scheduler, &mut sched_n1);
                                let la_ctx = LookaheadCtx {
                                    sched_cfg: &sched_cfg,
                                    scheduler: &scheduler,
                                    shared: &shared,
                                    seq_generated: &seq_generated,
                                    limits: (graph_max_kv_len, mtp_steps, false),
                                };
                                let next_la = if had_deferred {
                                    None
                                } else {
                                    plan_lookahead(&sched_n1, cur.bucket, true, &la_ctx)
                                };
                                shared
                                    .gpu_step_tokens
                                    .store(prev_b.max(0) as usize, Ordering::Release);
                                if !broadcast_cmd(&worker_txs, "ContinueLookahead", || {
                                    WorkerCmd::ContinueLookahead {
                                        next_lookahead: next_la,
                                        batch_size: prev_b,
                                    }
                                }) {
                                    shared.gpu_step_tokens.store(0, Ordering::Release);
                                    fatal_exit = true;
                                    break;
                                }
                                inflight = Some(InFlightWork {
                                    work: ScheduledWork::Standard(sched_n1),
                                    bucket: cur.bucket,
                                    lookahead_armed: next_la.is_some(),
                                    stream_slot: MainStreamSlot::Primary,
                                    started_at: Instant::now(),
                                    cancel_gate_flag: None,
                                });
                                main_dirty.mark(MainStreamSlot::Primary);
                                continue;
                            }
                            other => {
                                let drain_t0 = Instant::now();
                                if !broadcast_cmd(&worker_txs, "ContinueLookahead", || {
                                    WorkerCmd::ContinueLookahead {
                                        next_lookahead: None,
                                        batch_size: prev_b,
                                    }
                                }) {
                                    fatal_exit = true;
                                    break;
                                }
                                let Some(Some((spec_toks, spec_lps, _))) =
                                    recv_rank0_tokens(&worker_done_rxs[0])
                                else {
                                    fatal_exit = true;
                                    break;
                                };
                                if world_size > 1 {
                                    pending_acks.push_back(PendingAck::StandardTail);
                                }
                                if !pending_acks.is_empty()
                                    && !drain_pending_acks(&worker_done_rxs, &mut pending_acks)
                                {
                                    fatal_exit = true;
                                    break;
                                }
                                match other {
                                    Some(ScheduledWork::Standard(mut sched_n1)) => {
                                        requeue_unexecuted_step_ops(&mut scheduler, &mut sched_n1);
                                        let matched: Vec<i32> = sched_n1
                                            .seqs
                                            .iter()
                                            .filter_map(|m| {
                                                let idx = scheduled
                                                    .seqs
                                                    .iter()
                                                    .position(|s| s.seq_id == m.seq_id)?;
                                                spec_toks.get(idx).copied()
                                            })
                                            .collect();
                                        if matched.len() == sched_n1.seqs.len() {
                                            commit_standard_step(
                                                &mut scheduler,
                                                &sched_n1,
                                                &matched,
                                                spec_lps.as_deref(),
                                                &tokenizer,
                                                (
                                                    &mut pending_emissions,
                                                    &mut seq_generated,
                                                    &mut metrics,
                                                ),
                                                drain_t0.elapsed().as_secs_f64(),
                                            );
                                        }
                                    }
                                    Some(ScheduledWork::MtpRound(mut mtp)) => {
                                        scheduler
                                            .requeue_released_gdn_slots(&mtp.released_gdn_slots);
                                        scheduler.requeue_hicache_ops(
                                            &mtp.hicache_evict_ops,
                                            &mtp.hicache_prefetch_ops,
                                        );
                                        mtp.released_gdn_slots.clear();
                                        mtp.hicache_evict_ops.clear();
                                        mtp.hicache_prefetch_ops.clear();
                                    }
                                    None => {}
                                }
                            }
                        }
                    }
                } else {
                    for id in scheduler.commit_aborted_step(&scheduled) {
                        seq_generated.remove(&id);
                    }
                    metrics.publish(&shared, &scheduler, mtp_steps);
                }
            }
            ScheduledWork::MtpRound(scheduled_mtp) => {
                let Some(reply) =
                    recv_rank0_mtp_round_paced(&worker_done_rxs[0], &mtp_pacer, cur.started_at)
                else {
                    shared.gpu_step_tokens.store(0, Ordering::Release);
                    fatal_exit = true;
                    break;
                };
                mtp_pacer.observe(cur.started_at.elapsed().as_micros() as f64);
                shared.gpu_step_tokens.store(0, Ordering::Release);
                if world_size > 1 {
                    pending_acks.push_back(PendingAck::MtpRoundTail);
                }
                let active_seqs = scheduled_mtp.seq_ids.len();
                let active_k = scheduled_mtp.round.mtp_steps.max(0) as usize;
                let (commit_stats, maybe_sync) = if scheduled_mtp.has_stop_strings {
                    scheduler.commit_mtp_round_with_counts(
                        &scheduled_mtp,
                        &reply.drafts,
                        &reply.verify,
                        reply.accepted_counts.as_deref(),
                        reply.logprobs.as_deref(),
                        cur.bucket,
                        &tokenizer,
                    )
                } else {
                    let (cs, sync, deferred) = scheduler.commit_mtp_round_fast_with_counts(
                        &scheduled_mtp,
                        &reply.drafts,
                        &reply.verify,
                        reply.accepted_counts.as_deref(),
                        reply.logprobs.as_deref(),
                        cur.bucket,
                    );
                    pending_emissions.extend(deferred);
                    (cs, sync)
                };
                if !cur.stream_slot.is_primary()
                    && commit_stats.finished_seqs > 0
                    && lane_pool.is_some()
                {
                    // If a sequence finished on a restricted stream while an overlapped MTP_SYNC
                    // is still reading/writing its KV blocks on GPU, force a main-stream drain
                    // before the Prefill Lane can allocate those freshly-freed blocks.
                    main_dirty.mark(MainStreamSlot::Primary);
                }
                if let Some(sync_input) = maybe_sync {
                    let sync_arc = Arc::new(sync_input);
                    let sync_slot = if !cur.stream_slot.is_primary() {
                        cur.stream_slot
                    } else if let Some(ref p) = lane_pool {
                        if let Some(t) = p.in_flight_tier() {
                            MainStreamSlot::for_lane_tier(t)
                        } else if scheduler.has_active_lane_jobs() {
                            MainStreamSlot::for_lane_tier(mini_pd_ctrl.active_restricted_tier())
                        } else {
                            MainStreamSlot::Primary
                        }
                    } else {
                        MainStreamSlot::Primary
                    };
                    if reply.sync_launched_in_round {
                        scheduler.start_sync_sample(&scheduled_mtp, cur.started_at);
                        scheduler.retire_sync_sample();
                        deferred_mtp_sync = Some((sync_arc, sync_slot));
                    } else {
                        if !broadcast_cmd(&worker_txs, "MtpSync", || WorkerCmd::MtpSync {
                            input: Arc::clone(&sync_arc),
                            stream_slot: sync_slot,
                        }) {
                            fatal_exit = true;
                            break;
                        }
                        main_dirty.mark(sync_slot);
                        scheduler.start_sync_sample(&scheduled_mtp, cur.started_at);
                        pending_acks.push_back(PendingAck::MtpSyncAll);
                    }
                }
                let round_s = cur.started_at.elapsed().as_secs_f64();
                let round_us = (round_s.max(0.0) * 1_000_000.0).round() as u64;
                if active_k == mtp_steps {
                    mini_pd_ctrl.observe_decode_step(
                        cur.stream_slot,
                        active_seqs,
                        round_s * 1_000_000.0,
                    );
                }
                metrics.total_completion_tokens += commit_stats.decode_tokens as u64;
                metrics.total_mtp_rounds += commit_stats.mtp_rounds as u64;
                metrics.total_mtp_accepted += commit_stats.mtp_accepted_tokens as u64;
                metrics.spec.record_spec_batch(
                    active_seqs,
                    active_k,
                    commit_stats.mtp_rounds,
                    commit_stats.mtp_draft_proposed,
                    commit_stats.mtp_draft_accepted,
                    commit_stats.mtp_draft_delivered,
                    commit_stats.mtp_verified_tokens,
                    commit_stats.mtp_accepted_tokens,
                    round_us,
                );
                let had_trim = commit_stats.mtp_verified_tokens > commit_stats.mtp_accepted_tokens;
                shared.push_spec_round_sample(super::telemetry::SpecRoundSample {
                    wall_us: round_us as f32,
                    active_batch: active_seqs.min(u16::MAX as usize) as u16,
                    active_k: active_k.min(u8::MAX as usize) as u8,
                    overlapped_with_lane: !cur.stream_slot.is_primary(),
                    had_trim,
                    proposed: commit_stats.mtp_draft_proposed.min(u16::MAX as usize) as u16,
                    accepted: commit_stats.mtp_draft_accepted.min(u16::MAX as usize) as u16,
                    delivered: commit_stats.mtp_accepted_tokens.min(u16::MAX as usize) as u16,
                });
                if let Some(t) = reply.gpu_timing {
                    shared.push_spec_gpu_sample(super::telemetry::SpecGpuTimingSample {
                        draft_us: t.draft_us,
                        verify_us: t.verify_us,
                        total_gpu_us: t.total_gpu_us,
                        wall_us: round_us as f32,
                        active_batch: active_seqs.min(u16::MAX as usize) as u16,
                        active_k: active_k.min(u8::MAX as usize) as u8,
                        overlapped_with_lane: !cur.stream_slot.is_primary(),
                        had_trim,
                        fused_super_graph: t.fused_super_graph,
                    });
                }
                if round_s > 0.0 && commit_stats.decode_tokens > 0 {
                    metrics.last_decode_tps = commit_stats.decode_tokens as f64 / round_s;
                }
                metrics.dirty = true;
            }
        }

        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }
        absorb_awake_controls(&shared, &mut pending_controls);
        if pending_controls.sleep.is_some() {
            reject_incoming_fast(&shared);
            if !scheduler.has_work() && !scheduler.has_active_lane_jobs() {
                continue;
            }
        } else {
            drain_incoming_fast(&shared, &mut scheduler);
        }
        let awake = pending_controls.sleep.is_none();
        if !pump_lane!(awake, awake, None, true) {
            fatal_exit = true;
            break;
        }
        if !pending_controls.embeds.is_empty() {
            let max_len = pending_controls
                .embeds
                .front()
                .map_or(0, |e| e.token_seqs.iter().map(Vec::len).max().unwrap_or(0));
            if !scheduler.has_work() || scheduler.can_alloc_temp_embed(max_len) {
                continue;
            }
        }

        if let Some(buf) = bt_recycle.lock().pop() {
            scheduler.recycle_mtp_block_table(buf);
        }
        if let Some(next_work) = scheduler.schedule_next()
            && !dispatch_next!(next_work)
        {
            fatal_exit = true;
            break;
        }
    }

    // Immediately flip `is_alive() == false`, reject new submissions, fail pending control
    // commands, terminate all active/waiting/lane requests without fabricating FinishReason::Stop,
    // and publish clean zeroed queue/running stats BEFORE potentially slow lane/worker teardown.
    exit_guard.mark_exited_and_drain();
    drop(pending_controls);
    if !pending_emissions.is_empty() {
        scheduler.flush_emissions(std::mem::take(&mut pending_emissions), &tokenizer);
    }
    let aborted = scheduler.abort_all_requests();
    if aborted > 0 || fatal_exit || metrics.dirty {
        metrics.publish(&shared, &scheduler, mtp_steps);
    }
    if let Some(pool) = lane_pool.take() {
        pool.shutdown();
    }
    if !fatal_exit && !pending_acks.is_empty() {
        let _ = drain_pending_acks(&worker_done_rxs, &mut pending_acks);
    }
}

#[cfg(test)]
#[path = "single_node_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "single_node_control_tests.rs"]
mod control_tests;

#[cfg(test)]
#[path = "single_node_cancel_tests.rs"]
mod cancel_tests;

#[cfg(test)]
#[path = "single_node_lifecycle_tests.rs"]
mod lifecycle_tests;

#[cfg(test)]
#[path = "single_node_lane_stats_tests.rs"]
mod lane_stats_tests;

#[cfg(test)]
#[path = "single_node_lane_wake_tests.rs"]
mod lane_wake_tests;
