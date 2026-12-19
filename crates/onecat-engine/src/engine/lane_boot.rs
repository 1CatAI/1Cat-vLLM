// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Same-GPU Mini-PD Prefill Lane Boot, Runner Factory & Coordinator Pump.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::mpsc as std_mpsc;

use anyhow::Result;
use onecat_models::PrefillLaneRunner;
use onecat_ops::{Comm, Session, SmPartition};
use onecat_plan::{PrefillLaneTier, SM70ExecutionPlan};
use tracing::{error, info, warn};

use crate::scheduler::{ContinuousScheduler, ScheduledWork};

use super::lane_worker::{LaneRankBundle, LaneWorkerPool};
use super::single_node_control::{PendingAck, drain_pending_acks};
use super::types::{LoopMetrics, SharedState, WorkerCmd, WorkerResult};

type LaneRunnersRes = Result<Option<Vec<Box<dyn PrefillLaneRunner>>>>;

/// Moves per-rank lane `Session`s through `WorkerCmd::CreatePrefillLane` and always returns them
/// in rank order so `Session` lifetime never breaks on partial rank failure.
pub(super) fn create_lane_runners_via_workers(
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    lane_sessions: Vec<Session>,
    max_chunk_tokens: usize,
) -> (Vec<Session>, LaneRunnersRes) {
    if worker_txs.len() != lane_sessions.len() {
        return (
            lane_sessions,
            Err(anyhow::anyhow!("lane session/worker rank count mismatch")),
        );
    }
    let world_size = worker_txs.len();
    let mut rxs = Vec::with_capacity(world_size);
    let mut recovered: Vec<(usize, Session)> = Vec::with_capacity(world_size);
    let mut first_err: Option<anyhow::Error> = None;

    for (rank, (tx, sess)) in worker_txs.iter().zip(lane_sessions).enumerate() {
        let (rtx, rrx) = std_mpsc::channel();
        match tx.send(WorkerCmd::CreatePrefillLane {
            lane_sess: sess,
            max_chunk_tokens,
            reply_tx: rtx,
        }) {
            Ok(()) => rxs.push((rank, rrx)),
            Err(std_mpsc::SendError(WorkerCmd::CreatePrefillLane { lane_sess, .. })) => {
                recovered.push((rank, lane_sess));
                first_err.get_or_insert_with(|| anyhow::anyhow!("rank {rank} worker closed"));
            }
            Err(_) => {
                first_err.get_or_insert_with(|| anyhow::anyhow!("rank {rank} worker closed"));
            }
        }
    }

    let mut runners: Vec<(usize, Box<dyn PrefillLaneRunner>)> = Vec::with_capacity(world_size);
    let mut any_unsupported = false;
    for (rank, rx) in rxs {
        match rx.recv() {
            Ok((s, Ok(Some(r)))) => {
                recovered.push((rank, s));
                runners.push((rank, r));
            }
            Ok((s, Ok(None))) => {
                recovered.push((rank, s));
                any_unsupported = true;
            }
            Ok((s, Err(e))) => {
                recovered.push((rank, s));
                first_err.get_or_insert_with(|| e.context(format!("rank {rank} lane init failed")));
            }
            Err(_) => {
                first_err.get_or_insert_with(|| anyhow::anyhow!("rank {rank} lane reply closed"));
            }
        }
    }

    recovered.sort_by_key(|(rank, _)| *rank);
    let sessions_out = recovered.into_iter().map(|(_, s)| s).collect();
    if let Some(err) = first_err {
        drop(runners);
        return (sessions_out, Err(err));
    }
    if any_unsupported || runners.len() != world_size {
        drop(runners);
        return (sessions_out, Ok(None));
    }
    runners.sort_by_key(|(rank, _)| *rank);
    (
        sessions_out,
        Ok(Some(runners.into_iter().map(|(_, r)| r).collect())),
    )
}

/// Fail-safe boot helper called by `OnecatEngine::start` after main rank workers finish init.
/// Gracefully disables `plan.prefill_lane` and returns `None` on unsupported models or errors.
pub(super) fn try_boot_prefill_lane(
    plan: &mut SM70ExecutionPlan,
    devices: &[i32],
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
) -> Option<LaneWorkerPool> {
    if !plan.prefill_lane.enabled || devices.is_empty() || devices.len() != worker_txs.len() {
        return None;
    }
    let lane_sessions: Vec<Session> = match devices
        .iter()
        .map(|&d| Session::new(d))
        .collect::<std::result::Result<Vec<_>, _>>()
    {
        Ok(s) => s,
        Err(e) => {
            warn!(error = %e, "Prefill Lane Session::new failed; disabling");
            plan.prefill_lane
                .disable(format!("lane session init failed: {e}"));
            return None;
        }
    };
    let lane_comms: Vec<Option<Comm>> = if devices.len() > 1 {
        match Comm::create_local_p2p(&lane_sessions) {
            Ok(cs) => cs.into_iter().map(Some).collect(),
            Err(e) => {
                warn!(error = %e, "Prefill Lane P2P comm init failed; disabling");
                plan.prefill_lane
                    .disable(format!("lane P2P comm init failed: {e}"));
                return None;
            }
        }
    } else {
        vec![None]
    };

    let (lane_sessions, runners_res) =
        create_lane_runners_via_workers(worker_txs, lane_sessions, plan.prefill_lane.chunk_full);
    let runners = match runners_res {
        Ok(Some(rs)) => rs,
        Ok(None) => {
            info!("model runner does not expose PrefillLaneRunner; using Main Path only");
            plan.prefill_lane
                .disable("model runner does not support Prefill Lane");
            drop(lane_comms);
            drop(lane_sessions);
            return None;
        }
        Err(e) => {
            warn!(error = %e, "Prefill Lane runner creation failed; falling back to Main Path");
            plan.prefill_lane
                .disable(format!("lane runner init failed: {e}"));
            drop(lane_comms);
            drop(lane_sessions);
            return None;
        }
    };
    if let Some(min_c) = runners
        .iter()
        .map(|r| r.max_chunk_tokens())
        .filter(|&c| c > 0)
        .min()
        && min_c < plan.prefill_lane.chunk_full
    {
        plan.prefill_lane.chunk_full = min_c;
        plan.prefill_lane.chunk_restricted = plan.prefill_lane.chunk_restricted.min(min_c);
    }

    // Split each GPU ONCE into a hardware-disjoint SM pair: lane_part (e.g. 48/80 SMs) for
    // Prefill Lane Restricted tier, main_part (e.g. 32/80 SMs) for Main Decode while active.
    // Because {lane_part} ∩ {main_part} = ∅, concurrent TP4 P2P collectives never starve.
    let mut lane_parts = Vec::with_capacity(lane_sessions.len());
    let mut main_parts = Vec::with_capacity(lane_sessions.len());
    for sess in &lane_sessions {
        match SmPartition::create_pair(sess, plan.prefill_lane.restricted_sms) {
            Ok((lp, mp)) => {
                lane_parts.push(lp);
                main_parts.push(mp);
            }
            Err(e) => {
                warn!(error = %e, "Prefill Lane disjoint SM pair init failed; falling back to Main Path");
                plan.prefill_lane
                    .disable(format!("disjoint SM pair init failed: {e}"));
                drop((runners, lane_parts, main_parts, lane_comms, lane_sessions));
                return None;
            }
        }
    }
    for (tx, mp) in worker_txs.iter().zip(main_parts) {
        if tx
            .send(WorkerCmd::SetMainRestrictedPartition(Some(mp)))
            .is_err()
        {
            plan.prefill_lane
                .disable("rank worker closed during SM pair install");
            drop((runners, lane_parts, lane_comms, lane_sessions));
            return None;
        }
    }

    let bundles = lane_sessions
        .into_iter()
        .zip(lane_comms)
        .zip(lane_parts)
        .zip(runners)
        .enumerate()
        .map(
            |(rank, (((lane_sess, lane_comm), part_restricted), runner))| LaneRankBundle {
                rank,
                runner,
                part_restricted,
                lane_comm,
                lane_sess,
            },
        )
        .collect();
    match LaneWorkerPool::start(bundles, plan.prefill_lane.clone()) {
        Ok(pool) => Some(pool),
        Err(e) => {
            warn!(error = %e, "Prefill Lane SM partition boot failed; falling back to Main Path");
            for tx in worker_txs {
                let _ = tx.send(WorkerCmd::SetMainRestrictedPartition(None));
            }
            plan.prefill_lane
                .disable(format!("SM partition boot failed: {e}"));
            None
        }
    }
}

/// Rebuilds per-rank `PrefillLaneRunner`s from woken Main Path rank workers and reinstalls them.
pub(super) fn recreate_lane_runners_after_wake(
    pool: &mut LaneWorkerPool,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
) -> Result<bool> {
    let sessions = pool.take_sessions()?;
    let (sessions_back, res) =
        create_lane_runners_via_workers(worker_txs, sessions, pool.plan().chunk_full);
    match res {
        Ok(Some(runners)) => {
            pool.resume_after_wake(sessions_back, runners)?;
            Ok(true)
        }
        Ok(None) => {
            pool.return_sessions(sessions_back);
            Ok(false)
        }
        Err(e) => {
            pool.return_sessions(sessions_back);
            Err(e)
        }
    }
}

/// Tracks which lazy CUDA Graph buckets (`> 4`) have already been captured so the coordinator
/// drains any in-flight Mini-PD Prefill Lane chunk and runs one-time lazy graph capture cleanly
/// on `primary` (preventing concurrent `cudaStreamBeginCapture` vs `LaneWorker` execution).
#[derive(Default)]
pub(super) struct CapturedGraphTracker {
    decode: HashSet<usize>,
    mtp: HashSet<(usize, usize)>,
}

impl CapturedGraphTracker {
    pub(super) fn reset(&mut self) {
        self.decode.clear();
        self.mtp.clear();
    }

    /// Returns `true` when `work` must run exclusively on `primary` with zero concurrent
    /// Prefill Lane activity: one-time lazy CUDA Graph capture (`> 4`), multimodal vision
    /// prefill (dynamic scratch allocations), or active LoRA prefill/decode.
    pub(super) fn needs_exclusive_primary(
        &mut self,
        work: &ScheduledWork,
        graph_buckets: &[usize],
        mtp_graph_buckets: &[usize],
        max_kv: i32,
    ) -> bool {
        if let ScheduledWork::Standard(s) = work
            && (!s.input.vision_inputs.is_empty() || !s.input.lora_adapter_ids.is_empty())
        {
            return true;
        }
        self.needs_lazy_capture(work, graph_buckets, mtp_graph_buckets, max_kv)
    }

    pub(super) fn needs_lazy_capture(
        &mut self,
        work: &ScheduledWork,
        graph_buckets: &[usize],
        mtp_graph_buckets: &[usize],
        max_kv: i32,
    ) -> bool {
        match work {
            ScheduledWork::Standard(s) => {
                let inp = &s.input;
                if !inp.is_pure_decode
                    || !inp.lora_adapter_ids.is_empty()
                    || inp.max_kv_len > max_kv
                {
                    return false;
                }
                let Some(b) = graph_buckets
                    .iter()
                    .copied()
                    .find(|&cap| cap >= inp.num_seqs as usize)
                else {
                    return false;
                };
                b > 4 && self.decode.insert(b)
            }
            ScheduledWork::MtpRound(m) => {
                if m.round.max_kv_len > max_kv {
                    return false;
                }
                let Some(b) = mtp_graph_buckets
                    .iter()
                    .copied()
                    .find(|&cap| cap >= m.round.num_seqs as usize)
                else {
                    return false;
                };
                b > 4 && self.mtp.insert((b, m.round.mtp_steps as usize))
            }
        }
    }
}

fn record_lane_chunk_done(
    scheduler: &mut ContinuousScheduler,
    metrics: &mut LoopMetrics,
    shared: &SharedState,
    req_id: u64,
    next_pos: usize,
    elapsed_s: f64,
) {
    shared.lane_step_tokens.store(0, Ordering::Release);
    let prev = scheduler.lane_metrics().2;
    let _ = scheduler.complete_lane_chunk(req_id, next_pos);
    let delta = scheduler.lane_metrics().2.saturating_sub(prev);
    metrics.total_prompt_tokens = metrics.total_prompt_tokens.saturating_add(delta);
    if delta > 0 && elapsed_s > 0.0 {
        metrics.last_prefill_tps = delta as f64 / elapsed_s;
    }
    metrics.dirty = true;
}

fn handle_lane_failure(
    lane_pool: &mut Option<LaneWorkerPool>,
    scheduler: &mut ContinuousScheduler,
    metrics: &mut LoopMetrics,
    shared: &SharedState,
    reason: String,
) {
    shared.lane_step_tokens.store(0, Ordering::Release);
    if let Some(p) = lane_pool.take() {
        p.shutdown();
    }
    scheduler.disable_prefill_lane_and_requeue(reason);
    metrics.dirty = true;
}

/// Drains any in-flight `LaneWorkerPool` chunk (both `Restricted` and `Full` tiers) cleanly.
pub(super) fn drain_any_lane_chunk(
    lane_pool: &mut Option<LaneWorkerPool>,
    scheduler: &mut ContinuousScheduler,
    metrics: &mut LoopMetrics,
    shared: &SharedState,
) {
    let Some(pool) = lane_pool.as_mut() else {
        shared.lane_step_tokens.store(0, Ordering::Release);
        return;
    };
    if !pool.is_busy() {
        shared.lane_step_tokens.store(0, Ordering::Release);
        return;
    }
    match pool.wait_in_flight() {
        Ok(Some((req_id, next_pos, elapsed_s))) => {
            record_lane_chunk_done(scheduler, metrics, shared, req_id, next_pos, elapsed_s);
        }
        Ok(None) => {
            shared.lane_step_tokens.store(0, Ordering::Release);
        }
        Err(e) => {
            error!(error = %e, "Prefill Lane drain failed; falling back to Main Path");
            handle_lane_failure(
                lane_pool,
                scheduler,
                metrics,
                shared,
                format!("lane drain failed: {e}"),
            );
        }
    }
}

/// Tracks un-synced main-path GPU work across `primary` (80 SMs) and `main_restricted` (32 SMs)
/// so the coordinator always drains overlapping streams before transitioning into `LaneOnly (80 SMs)`
/// or from `MainOnly (80 SMs)` into `DualDisjoint (32+48 SMs)`, with zero steady-state sync cost.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MainStreamDirty {
    pub(super) primary: bool,
    pub(super) restricted: bool,
}

impl MainStreamDirty {
    #[inline]
    pub(super) fn mark(&mut self, on_primary: bool) {
        if on_primary {
            self.primary = true;
            self.restricted = false;
        } else {
            self.restricted = true;
        }
    }

    #[inline]
    pub(super) fn clear(&mut self) {
        self.primary = false;
        self.restricted = false;
    }

    #[inline]
    pub(super) fn needs_drain(&self, tier: PrefillLaneTier) -> bool {
        self.primary || (tier == PrefillLaneTier::Full && self.restricted)
    }
}

/// Ensures every TP rank's main-path GPU streams (`primary` + `main_restricted`) are synced
/// before `pump_prefill_lane` transitions into `LaneOnly (Full 80 SMs)` or from `MainOnly (80 SMs)`
/// into `DualDisjoint (32+48 SMs)` (zero overhead in steady-state `DualDisjoint`).
#[allow(clippy::too_many_arguments)]
pub(super) fn drain_primary_before_lane(
    lane_pool: &Option<LaneWorkerPool>,
    scheduler: &ContinuousScheduler,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
    pending_acks: &mut VecDeque<PendingAck>,
    dirty: &mut MainStreamDirty,
    tier: PrefillLaneTier,
) -> bool {
    if !dirty.needs_drain(tier)
        || lane_pool.is_none()
        || lane_pool.as_ref().is_some_and(LaneWorkerPool::is_busy)
        || !scheduler.has_pending_lane_work()
    {
        return true;
    }
    if !pending_acks.is_empty() && !drain_pending_acks(worker_done_rxs, pending_acks) {
        return false;
    }
    for tx in worker_txs {
        if tx.send(WorkerCmd::DrainPrimary).is_err() {
            error!("rank worker channel disconnected during DrainPrimary");
            return false;
        }
    }
    for (rank, rx) in worker_done_rxs.iter().enumerate() {
        match rx.recv() {
            Ok(Ok(WorkerResult::Synced)) => {}
            Ok(Err(e)) => {
                error!(rank, error = %e, "DrainPrimary failed on rank worker");
                return false;
            }
            _ => {
                error!(rank, "rank worker channel closed during DrainPrimary");
                return false;
            }
        }
    }
    dirty.clear();
    true
}

/// Drains any in-flight whole-GPU (`Full`) lane chunk (or any active lane chunk before a one-time
/// lazy CUDA Graph capture) and returns whether Main Path should run on `main_restricted`.
pub(super) fn prepare_main_dispatch_stream(
    lane_pool: &mut Option<LaneWorkerPool>,
    scheduler: &mut ContinuousScheduler,
    metrics: &mut LoopMetrics,
    shared: &SharedState,
    needs_lazy_capture: bool,
) -> bool {
    if needs_lazy_capture {
        drain_any_lane_chunk(lane_pool, scheduler, metrics, shared);
        return false;
    }
    drain_full_lane_chunk(lane_pool, scheduler, metrics, shared);
    lane_pool.is_some()
        && (lane_pool.as_ref().is_some_and(LaneWorkerPool::is_busy)
            || scheduler.has_active_lane_jobs())
}

/// Drains an in-flight whole-GPU (`Full` tier) lane chunk before Main Path launches work so
/// an 80-SM lane chunk never overlaps Main Path on the same GPU.
pub(super) fn drain_full_lane_chunk(
    lane_pool: &mut Option<LaneWorkerPool>,
    scheduler: &mut ContinuousScheduler,
    metrics: &mut LoopMetrics,
    shared: &SharedState,
) {
    let Some(pool) = lane_pool.as_mut() else {
        return;
    };
    if pool.in_flight_tier() != Some(PrefillLaneTier::Full) {
        return;
    }
    match pool.wait_in_flight() {
        Ok(Some((req_id, next_pos, elapsed_s))) => {
            record_lane_chunk_done(scheduler, metrics, shared, req_id, next_pos, elapsed_s);
        }
        Ok(None) => {
            shared.lane_step_tokens.store(0, Ordering::Release);
        }
        Err(e) => {
            error!(error = %e, "Prefill Lane Full-tier drain failed; falling back to Main Path");
            handle_lane_failure(
                lane_pool,
                scheduler,
                metrics,
                shared,
                format!("lane drain failed: {e}"),
            );
        }
    }
}

/// Coordinator bundle for `pump_prefill_lane`, keeping call sites compact and enforcing strict
/// 3-mode SM disjointness (`MainOnly 80` / `LaneOnly 80` / `DualDisjoint 32+48`).
pub(super) struct LanePumpCtx<'a> {
    pub(super) lane_pool: &'a mut Option<LaneWorkerPool>,
    pub(super) scheduler: &'a mut ContinuousScheduler,
    pub(super) metrics: &'a mut LoopMetrics,
    pub(super) shared: &'a SharedState,
    pub(super) worker_txs: &'a [std_mpsc::Sender<WorkerCmd>],
    pub(super) worker_done_rxs: &'a [std_mpsc::Receiver<Result<WorkerResult>>],
    pub(super) pending_acks: &'a mut VecDeque<PendingAck>,
    pub(super) main_dirty: &'a mut MainStreamDirty,
}

/// Coordinator flags for `pump_prefill_lane`.
/// `allow_demote` MUST be `false` whenever an uncommitted Main Path step is in-flight on GPU so
/// `demote_running_long_prefills_to_lane()` never removes or preempts an in-flight sequence.
#[derive(Clone, Copy)]
pub(super) struct LanePumpOpts {
    pub(super) allow_admit: bool,
    pub(super) allow_demote: bool,
    pub(super) main_in_flight_on_primary: bool,
    pub(super) main_has_in_flight: bool,
    pub(super) can_drain_primary: bool,
}

/// Non-blocking Coordinator pump: polls completed chunks, cancels idle aborted jobs,
/// admits waiting long prompts, and dispatches the next dynamic-tier chunk while enforcing
/// strict 3-mode SM disjointness (`MainOnly 80` / `LaneOnly 80` / `DualDisjoint 32+48`).
/// Returns `false` only if a rank worker channel fails during `DrainPrimary`.
pub(super) fn pump_prefill_lane(ctx: &mut LanePumpCtx<'_>, opts: LanePumpOpts) -> bool {
    let Some(pool) = ctx.lane_pool.as_mut() else {
        ctx.shared.lane_step_tokens.store(0, Ordering::Release);
        return true;
    };
    match pool.try_poll_done() {
        Ok(Some((req_id, next_pos, elapsed_s))) => {
            record_lane_chunk_done(
                ctx.scheduler,
                ctx.metrics,
                ctx.shared,
                req_id,
                next_pos,
                elapsed_s,
            );
        }
        Ok(None) => {}
        Err(e) => {
            error!(error = %e, "Prefill Lane chunk execution failed; falling back to Main Path");
            handle_lane_failure(
                ctx.lane_pool,
                ctx.scheduler,
                ctx.metrics,
                ctx.shared,
                format!("lane execution failed: {e}"),
            );
            return true;
        }
    }
    if ctx.scheduler.cancel_idle_lane_jobs() > 0 {
        ctx.metrics.dirty = true;
    }
    if opts.allow_demote && ctx.scheduler.demote_running_long_prefills_to_lane() > 0 {
        ctx.main_dirty.mark(true);
        ctx.metrics.dirty = true;
    }
    if opts.allow_admit && ctx.scheduler.try_admit_to_lane() > 0 {
        ctx.metrics.dirty = true;
    }
    if ctx.scheduler.flush_ready_lane_jobs_if_needed() > 0 {
        ctx.metrics.dirty = true;
    }
    if !ctx.lane_pool.as_ref().is_some_and(LaneWorkerPool::is_busy)
        && !opts.main_in_flight_on_primary
    {
        let tier = if ctx.scheduler.running_count() == 0
            && !opts.main_has_in_flight
            && ctx.pending_acks.is_empty()
            && !ctx.scheduler.has_waiting_short_prompt()
        {
            PrefillLaneTier::Full
        } else {
            PrefillLaneTier::Restricted
        };
        if ctx.main_dirty.needs_drain(tier) {
            if !opts.can_drain_primary {
                return true;
            }
            if !drain_primary_before_lane(
                ctx.lane_pool,
                ctx.scheduler,
                ctx.worker_txs,
                ctx.worker_done_rxs,
                ctx.pending_acks,
                ctx.main_dirty,
                tier,
            ) {
                return false;
            }
        }
        let Some(pool) = ctx.lane_pool.as_mut() else {
            return true;
        };
        if let Some(task) = ctx.scheduler.next_lane_chunk(tier) {
            let chunk_tokens = task.input.step.num_tokens.max(0) as usize;
            ctx.shared
                .lane_step_tokens
                .store(chunk_tokens, Ordering::Release);
            if let Err(e) =
                pool.dispatch_chunk(task.req_id, task.next_computed_tokens, task.input, tier)
            {
                error!(req_id = task.req_id, error = %e, "Prefill Lane dispatch failed; fallback");
                handle_lane_failure(
                    ctx.lane_pool,
                    ctx.scheduler,
                    ctx.metrics,
                    ctx.shared,
                    format!("lane dispatch failed: {e}"),
                );
            } else {
                ctx.metrics.dirty = true;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use onecat_models::{MtpRoundInput, StepInput};

    fn dummy_step(num_seqs: i32, is_pure_decode: bool) -> ScheduledWork {
        ScheduledWork::Standard(crate::scheduler::ScheduledStep {
            input: StepInput {
                token_ids: vec![1; num_seqs as usize],
                positions: vec![1; num_seqs as usize],
                slot_mapping: vec![0; num_seqs as usize],
                block_table: vec![0; num_seqs as usize],
                max_blocks_per_seq: 1,
                seq_lens: vec![2; num_seqs as usize],
                query_start_loc: (0..=num_seqs).collect(),
                state_slots: vec![0; num_seqs as usize],
                reset_state_slots: Vec::new(),
                logit_token_indices: (0..num_seqs).collect(),
                num_seqs,
                num_tokens: num_seqs,
                max_q_len: 1,
                max_kv_len: 16,
                is_pure_decode,
                mtp_shifted_tokens: Vec::new(),
                mtp_seq_slots: Vec::new(),
                mtp_produces_output: Vec::new(),
                engram_prefix_seeds: Vec::new(),
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: Vec::new(),
                lora_adapter_ids: Vec::new(),
            },
            seqs: Vec::new(),
            restore_gdn_copies: Vec::new(),
            save_gdn_copies: Vec::new(),
            pending_gdn_saves: Vec::new(),
            pinned_restore_hashes: Vec::new(),
            released_gdn_slots: Vec::new(),
            hicache_evict_ops: Vec::new(),
            hicache_prefetch_ops: Vec::new(),
            ngram_prefix_seeds: Vec::new(),
            penalty_csr: None,
        })
    }

    fn dummy_mtp(num_seqs: i32, mtp_steps: i32) -> ScheduledWork {
        ScheduledWork::MtpRound(crate::scheduler::ScheduledMtpRound {
            round: MtpRoundInput {
                num_seqs,
                mtp_steps,
                last_accepted_tokens: vec![1; num_seqs as usize],
                base_kv_lens: vec![16; num_seqs as usize],
                verify_slot_mapping: vec![0; (num_seqs * (mtp_steps + 1)) as usize],
                block_table: vec![0; num_seqs as usize],
                max_blocks_per_seq: 1,
                max_kv_len: 32,
                state_slots: vec![0; num_seqs as usize],
                out_state_slots: vec![0; (num_seqs * (mtp_steps + 1)) as usize],
                mtp_seq_slots: vec![0; num_seqs as usize],
                materialize_logits: false,
                sampled_topk_only: false,
                rope_pos_deltas: Vec::new(),
                external_drafts: Vec::new(),
                draft_sampling: Vec::new(),
            },
            seq_ids: vec![1; num_seqs as usize],
            sampling: Vec::new(),
            penalty_csr: None,
            token_masks: Vec::new(),
            all_pure_greedy: true,
            seeds: Vec::new(),
            has_stop_strings: false,
            old_gdn_slots: Vec::new(),
            released_gdn_slots: Vec::new(),
            hicache_evict_ops: Vec::new(),
            hicache_prefetch_ops: Vec::new(),
            suffix_round: false,
        })
    }

    #[test]
    fn captured_graph_tracker_guards_only_first_lazy_bucket_over_four() {
        let mut tracker = CapturedGraphTracker::default();
        let buckets = [1, 2, 4, 8, 16];
        // Eager buckets <= 4 and prefill steps never trigger lazy-capture lane drain.
        assert!(!tracker.needs_lazy_capture(&dummy_step(4, true), &buckets, &buckets, 128));
        assert!(!tracker.needs_lazy_capture(&dummy_step(8, false), &buckets, &buckets, 128));
        assert!(!tracker.needs_lazy_capture(&dummy_mtp(4, 7), &buckets, &buckets, 128));
        // First dispatch of bucket 8 triggers once, then subsequent dispatches skip drain.
        assert!(tracker.needs_lazy_capture(&dummy_step(8, true), &buckets, &buckets, 128));
        assert!(!tracker.needs_lazy_capture(&dummy_step(8, true), &buckets, &buckets, 128));
        assert!(tracker.needs_lazy_capture(&dummy_mtp(8, 7), &buckets, &buckets, 128));
        assert!(!tracker.needs_lazy_capture(&dummy_mtp(8, 7), &buckets, &buckets, 128));
        // Reset after Sleep/Wake re-arms lazy capture guard.
        tracker.reset();
        assert!(tracker.needs_lazy_capture(&dummy_mtp(8, 7), &buckets, &buckets, 128));
    }

    #[test]
    fn needs_exclusive_primary_guards_vision_and_lora_steps() {
        let mut tracker = CapturedGraphTracker::default();
        let buckets = [1, 2, 4, 8];
        let mut vision_step = dummy_step(1, false);
        if let ScheduledWork::Standard(ref mut s) = vision_step {
            let img =
                std::sync::Arc::new(onecat_vision::RgbImage::solid(28, 28, [1, 2, 3]).unwrap());
            s.input.vision_inputs.push(onecat_models::VisionStepInput {
                image: img,
                video_frames: Vec::new(),
                content_hash: 1,
                grid_thw: Some([1, 2, 2]),
                step_token_positions: vec![0],
            });
        }
        assert!(tracker.needs_exclusive_primary(&vision_step, &buckets, &buckets, 128));

        let mut lora_step = dummy_step(1, true);
        if let ScheduledWork::Standard(ref mut s) = lora_step {
            s.input.lora_adapter_ids.push(0);
        }
        assert!(tracker.needs_exclusive_primary(&lora_step, &buckets, &buckets, 128));

        let plain_decode = dummy_step(2, true);
        assert!(!tracker.needs_exclusive_primary(&plain_decode, &buckets, &buckets, 128));
    }

    #[test]
    fn main_stream_dirty_drains_restricted_only_before_full_tier() {
        let mut dirty = MainStreamDirty::default();
        assert!(!dirty.needs_drain(PrefillLaneTier::Restricted));
        assert!(!dirty.needs_drain(PrefillLaneTier::Full));

        // DualDisjoint (main_restricted) needs NO sync before Restricted (48 SMs),
        // but MUST drain before LaneOnly Full (80 SMs).
        dirty.mark(false);
        assert!(!dirty.needs_drain(PrefillLaneTier::Restricted));
        assert!(dirty.needs_drain(PrefillLaneTier::Full));

        // MainOnly (primary 80 SMs) must drain before both Restricted and Full tiers.
        dirty.mark(true);
        assert!(dirty.needs_drain(PrefillLaneTier::Restricted));
        assert!(dirty.needs_drain(PrefillLaneTier::Full));
        assert!(!dirty.restricted);

        dirty.clear();
        assert!(!dirty.needs_drain(PrefillLaneTier::Full));
    }
}
