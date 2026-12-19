// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Coordinator Control-Plane Handlers (RAII Exit Guard, Sleep/Wake & GPU Embeddings).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::{Arc, mpsc as std_mpsc};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use onecat_models::StepInput;
use onecat_models::blocks::{PoolingStrategy, pool_and_normalize};
use onecat_plan::SpecAccelPolicy;
use tracing::{error, warn};

use crate::request::{GenerateRequest, TokenLogprobInfo};
use crate::scheduler::{ContinuousScheduler, ScheduledStep};

use super::lane_boot::{drain_any_lane_chunk, recreate_lane_runners_after_wake};
use super::lane_worker::LaneWorkerPool;
use super::types::{
    ControlCmd, EmbedReplyTx, LoopMetrics, RankInitReport, SchedulerRebuildConfig, SharedState,
    SleepReport, SleepState, WakeReport, WorkerCmd, WorkerResult, intersect_captured_spec_ks,
    reject_incoming_fast, take_control_cmd,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PendingAck {
    StandardTail,
    MtpRoundTail,
    MtpSyncAll,
}

/// Re-queues side-effect ops (released GDN slots & HiCache DMA ops) that were drained into a
/// `ScheduledStep` consumed locally via OverlapScheduler v2 without sending `WorkerCmd::Step`.
pub(super) fn requeue_unexecuted_step_ops(
    scheduler: &mut ContinuousScheduler,
    step: &mut ScheduledStep,
) -> bool {
    let had_ops = !step.released_gdn_slots.is_empty()
        || !step.hicache_evict_ops.is_empty()
        || !step.hicache_prefetch_ops.is_empty();
    if !step.released_gdn_slots.is_empty() {
        scheduler.requeue_released_gdn_slots(&step.released_gdn_slots);
        step.released_gdn_slots.clear();
    }
    if !step.hicache_evict_ops.is_empty() || !step.hicache_prefetch_ops.is_empty() {
        scheduler.requeue_hicache_ops(&step.hicache_evict_ops, &step.hicache_prefetch_ops);
        step.hicache_evict_ops.clear();
        step.hicache_prefetch_ops.clear();
    }
    had_ops
}

pub(super) type Rank0TokenReply = (Vec<i32>, Option<Vec<Option<TokenLogprobInfo>>>, bool);

pub(super) fn recv_rank0_tokens(
    rx: &std_mpsc::Receiver<Result<WorkerResult>>,
) -> Option<Option<Rank0TokenReply>> {
    match rx.recv() {
        Ok(Ok(WorkerResult::Tokens {
            tokens,
            logprobs,
            lookahead_launched,
        })) => Some(Some((tokens, logprobs, lookahead_launched))),
        Ok(Ok(WorkerResult::Aborted)) => Some(None),
        Ok(Err(e)) => {
            error!(rank = 0, error = %e, "rank 0 worker step execution failed");
            None
        }
        _ => {
            error!(
                rank = 0,
                "rank 0 worker channel closed or unexpected variant"
            );
            None
        }
    }
}

pub(super) fn drain_pending_acks(
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
    pending_acks: &mut VecDeque<PendingAck>,
) -> bool {
    while let Some(ack) = pending_acks.pop_front() {
        let (skip, label) = match ack {
            PendingAck::StandardTail => (1, "Standard step"),
            PendingAck::MtpRoundTail => (1, "MtpRound"),
            PendingAck::MtpSyncAll => (0, "MtpSync"),
        };
        let mut failed = false;
        for (rank, rx) in worker_done_rxs.iter().enumerate().skip(skip) {
            let ok = match rx.recv() {
                Ok(Ok(ref r)) => match ack {
                    PendingAck::StandardTail => {
                        matches!(r, WorkerResult::Tokens { .. } | WorkerResult::Aborted)
                    }
                    PendingAck::MtpRoundTail => matches!(r, WorkerResult::MtpRound { .. }),
                    PendingAck::MtpSyncAll => matches!(r, WorkerResult::Synced),
                },
                Ok(Err(e)) => {
                    error!(rank, label, error = %e, "rank worker execution failed");
                    false
                }
                Err(_) => {
                    error!(rank, label, "rank worker channel closed");
                    false
                }
            };
            if !ok {
                failed = true;
            }
        }
        if failed {
            return false;
        }
    }
    true
}

const BYTES_PER_MIB: f64 = 1024.0 * 1024.0;

pub(super) type PendingSleep = (Instant, std_mpsc::Sender<Result<SleepReport>>);

pub(super) struct PendingEmbed {
    pub(super) token_seqs: Vec<Vec<i32>>,
    pub(super) pooling: PoolingStrategy,
    pub(super) dimensions: Option<usize>,
    pub(super) reply_tx: EmbedReplyTx,
}

/// Holds in-flight coordinator control commands; `Drop` guarantees callers receive an immediate
/// error instead of hanging if the coordinator exits or unwinds unexpectedly.
#[derive(Default)]
pub(super) struct PendingControls {
    pub(super) sleep: Option<PendingSleep>,
    pub(super) embeds: VecDeque<PendingEmbed>,
}

impl Drop for PendingControls {
    fn drop(&mut self) {
        if let Some((_, reply_tx)) = self.sleep.take() {
            let _ = reply_tx.send(Err(anyhow::anyhow!("engine shut down")));
        }
        while let Some(embed) = self.embeds.pop_front() {
            let _ = embed
                .reply_tx
                .send(Err(anyhow::anyhow!("engine shut down")));
        }
    }
}

/// RAII guard installed at the top of `coordinator_loop` that atomically marks
/// `shared.coordinator_exited = true` and drains all queued `control_cmd` & `incoming` entries.
pub(super) struct CoordinatorExitGuard<'a> {
    shared: &'a SharedState,
}

impl<'a> CoordinatorExitGuard<'a> {
    pub(super) fn new(shared: &'a SharedState) -> Self {
        Self { shared }
    }

    /// Idempotently marks the coordinator dead, fails queued control commands, and cancels/drops
    /// queued incoming requests so no caller hangs waiting on a stopped coordinator.
    pub(super) fn mark_exited_and_drain(&self) {
        self.shared.gpu_step_tokens.store(0, Ordering::Release);
        self.shared.lane_step_tokens.store(0, Ordering::Release);
        let drained_ctrl: Vec<ControlCmd> = {
            let mut q = self.shared.control_cmd.lock();
            self.shared.coordinator_exited.store(true, Ordering::SeqCst);
            self.shared.has_control.store(false, Ordering::Release);
            q.drain(..).collect()
        };
        for cmd in drained_ctrl {
            fail_control_cmd(cmd, "engine shut down");
        }
        let drained_inc: Vec<GenerateRequest> = {
            let mut inc = self.shared.incoming.lock();
            self.shared.has_incoming.store(false, Ordering::Release);
            self.shared.incoming_reqs.store(0, Ordering::Release);
            inc.drain(..).collect()
        };
        for req in drained_inc {
            req.cancel.cancel();
            drop(req);
        }
        self.shared.wake.notify_all();
    }
}

impl Drop for CoordinatorExitGuard<'_> {
    fn drop(&mut self) {
        self.mark_exited_and_drain();
    }
}

pub(super) fn fail_control_cmd(cmd: ControlCmd, msg: &str) {
    match cmd {
        ControlCmd::Sleep { reply_tx, .. } => {
            let _ = reply_tx.send(Err(anyhow::anyhow!("{msg}")));
        }
        ControlCmd::Wake { reply_tx } => {
            let _ = reply_tx.send(Err(anyhow::anyhow!("{msg}")));
        }
        ControlCmd::Embed { reply_tx, .. } => {
            let _ = reply_tx.send(Err(anyhow::anyhow!("{msg}")));
        }
        ControlCmd::Pd(pd) => pd.fail(msg),
    }
}

pub(super) fn sleep_report(freed: u64, rem: u64) -> SleepReport {
    SleepReport {
        sleeping: true,
        freed_vram_mb: freed as f64 / BYTES_PER_MIB,
        remaining_vram_mb: rem as f64 / BYTES_PER_MIB,
    }
}

/// Absorbs all queued control commands while the engine is awake.
pub(super) fn absorb_awake_controls(shared: &SharedState, pending: &mut PendingControls) {
    while let Some(cmd) = take_control_cmd(shared) {
        match cmd {
            ControlCmd::Sleep {
                drain_timeout,
                reply_tx,
            } => {
                shared.sleeping.store(true, Ordering::SeqCst);
                if let Some((_, old_tx)) = pending
                    .sleep
                    .replace((Instant::now() + drain_timeout, reply_tx))
                {
                    let _ = old_tx.send(Err(anyhow::anyhow!("superseded by newer sleep request")));
                }
            }
            ControlCmd::Wake { reply_tx } => {
                let _ = reply_tx.send(Ok(WakeReport {
                    sleeping: false,
                    wake_s: 0.0,
                }));
            }
            ControlCmd::Embed {
                token_seqs,
                pooling,
                dimensions,
                reply_tx,
            } => {
                pending.embeds.push_back(PendingEmbed {
                    token_seqs,
                    pooling,
                    dimensions,
                    reply_tx,
                });
            }
            ControlCmd::Pd(pd) => pd.fail("PD disaggregation requires PP > 1 mode"),
        }
    }
}

pub(super) fn execute_sleep_workers(
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
) -> Result<(u64, u64)> {
    for tx in worker_txs {
        if tx.send(WorkerCmd::Sleep).is_err() {
            bail!("rank worker channel closed during Sleep");
        }
    }
    let mut total_freed = 0u64;
    let mut total_remaining = 0u64;
    for (rank, rx) in worker_done_rxs.iter().enumerate() {
        match rx.recv() {
            Ok(Ok(WorkerResult::Slept {
                freed_vram_bytes,
                remaining_vram_bytes,
            })) => {
                total_freed = total_freed.saturating_add(freed_vram_bytes);
                total_remaining = total_remaining.saturating_add(remaining_vram_bytes);
            }
            Ok(Ok(_)) => bail!("unexpected WorkerResult variant from rank {rank} during Sleep"),
            Ok(Err(e)) => bail!("rank {rank} failed to sleep: {e}"),
            Err(_) => bail!("rank {rank} worker channel closed during Sleep"),
        }
    }
    Ok((total_freed, total_remaining))
}

pub(super) fn execute_wake_workers(
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
) -> Result<(f64, Vec<RankInitReport>)> {
    let t0 = Instant::now();
    for tx in worker_txs {
        if tx.send(WorkerCmd::Wake).is_err() {
            bail!("rank worker channel closed during Wake");
        }
    }
    // Drain every response even after a peer error. An unread Woken reply would otherwise
    // be consumed by the next wake attempt.
    let mut reports = Vec::with_capacity(worker_done_rxs.len());
    let mut failure = None;
    for (rank, rx) in worker_done_rxs.iter().enumerate() {
        let err = match rx.recv() {
            Ok(Ok(WorkerResult::Woken(rep))) => {
                reports.push(*rep);
                continue;
            }
            Ok(Ok(_)) => {
                anyhow::anyhow!("unexpected WorkerResult variant from rank {rank} during Wake")
            }
            Ok(Err(e)) => e.context(format!("rank {rank} failed to wake")),
            Err(_) => bail!("rank {rank} worker channel closed during Wake"),
        };
        failure.get_or_insert(err);
    }
    if let Some(err) = failure {
        if !reports.is_empty() {
            execute_sleep_workers(worker_txs, worker_done_rxs)?;
        }
        return Err(err);
    }
    reports.sort_by_key(|r| r.rank);
    Ok((t0.elapsed().as_secs_f64(), reports))
}

pub(super) fn apply_wake_reports(
    reports: &[RankInitReport],
    sched_cfg: &SchedulerRebuildConfig,
    scheduler: &mut ContinuousScheduler,
    graph_buckets: &mut Vec<usize>,
    mtp_graph_buckets: &mut Vec<usize>,
    mtp_steps: &mut usize,
    graph_max_kv_len: &mut i32,
) {
    let Some(r0) = reports.first() else {
        return;
    };
    *graph_buckets = r0.lazy_buckets.clone();
    let active_mtp = reports.iter().map(|r| r.mtp_steps).min().unwrap_or(0);
    let active_mtp_mb = reports.iter().map(|r| r.mtp_max_batch).min().unwrap_or(0);
    *mtp_steps = active_mtp;
    *mtp_graph_buckets = if active_mtp > 0 {
        r0.mtp_lazy_buckets.clone()
    } else {
        Vec::new()
    };
    *graph_max_kv_len = reports
        .iter()
        .map(|r| r.graph_max_kv_len)
        .min()
        .unwrap_or(0);
    let kv_blocks = reports
        .iter()
        .map(|r| r.usable_kv_blocks)
        .min()
        .unwrap_or(scheduler.kv_blocks_total());
    let gdn_slots = reports
        .iter()
        .map(|r| r.usable_gdn_slots)
        .min()
        .unwrap_or(sched_cfg.max_concurrency);
    let gdn_pfx = reports
        .iter()
        .map(|r| r.num_gdn_prefix_slots)
        .min()
        .unwrap_or(0);
    let kv_host_bpb = reports
        .iter()
        .map(|r| r.kv_host_bytes_per_block)
        .min()
        .unwrap_or(0);
    let gdn_host_bps = reports
        .iter()
        .map(|r| r.gdn_host_bytes_per_slot)
        .min()
        .unwrap_or(0);
    let captured_spec_ks = intersect_captured_spec_ks(reports, active_mtp);
    let uses_ngram = r0.accel.as_ref().map_or(sched_cfg.uses_ngram_drafter, |a| {
        a.spec.policy == SpecAccelPolicy::NgramLookup && a.spec.active
    });
    let (suffix_on, suffix_ok) = scheduler.suffix_switch();
    *scheduler = sched_cfg
        .build(
            kv_blocks,
            gdn_slots,
            gdn_pfx,
            r0.gdn_prefix_slot_start,
            active_mtp,
            active_mtp_mb,
            kv_host_bpb,
            gdn_host_bps,
        )
        .with_ngram_prefix_seed(uses_ngram && active_mtp > 0)
        .with_captured_spec_ks(captured_spec_ks)
        .with_suffix_drafts(suffix_on, suffix_ok);
}

/// Runs real GPU last-layer hidden-state extraction for one batched `ControlCmd::Embed` using
/// isolated temporary KV/state slots freed unconditionally after each input sequence.
/// Caller MUST drain `pending_emissions` and `pending_acks` before calling.
pub(super) fn execute_embed_request(
    req: &PendingEmbed,
    sched_cfg: &SchedulerRebuildConfig,
    scheduler: &mut ContinuousScheduler,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
) -> Result<Vec<(Vec<f32>, usize)>> {
    let hidden_size = sched_cfg.hidden_size.max(1);
    let prefill_chunk = sched_cfg.prefill_chunk.max(1);
    let max_context = sched_cfg.max_context;
    let mut out = Vec::with_capacity(req.token_seqs.len());

    for tokens in &req.token_seqs {
        if tokens.is_empty() {
            let out_dim = req.dimensions.unwrap_or(hidden_size).min(hidden_size);
            out.push((vec![0.0f32; out_dim], 0));
            continue;
        }
        if tokens.len() > max_context {
            bail!(
                "embedding input length {} exceeds max_context {}",
                tokens.len(),
                max_context
            );
        }
        let (temp_id, gdn_slot, slots, bt, mut first_evict_ops) =
            scheduler.alloc_temp_embed_seq(tokens.len())?;

        let run_res = (|| -> Result<Vec<f32>> {
            let mut all_hidden = Vec::with_capacity(tokens.len() * hidden_size);
            let mut start = 0usize;
            while start < tokens.len() {
                let end = (start + prefill_chunk).min(tokens.len());
                let chunk_len = end - start;
                let step = Arc::new(StepInput {
                    lora_adapter_ids: Vec::new(),
                    num_tokens: chunk_len as i32,
                    num_seqs: 1,
                    token_ids: tokens[start..end].to_vec(),
                    positions: (start..end).map(|p| p as i32).collect(),
                    slot_mapping: slots[start..end].to_vec(),
                    block_table: bt.clone(),
                    max_blocks_per_seq: bt.len().max(1) as i32,
                    seq_lens: vec![end as i32],
                    query_start_loc: vec![0, chunk_len as i32],
                    state_slots: vec![gdn_slot],
                    reset_state_slots: if start == 0 {
                        vec![gdn_slot]
                    } else {
                        Vec::new()
                    },
                    logit_token_indices: vec![(chunk_len - 1) as i32],
                    max_q_len: chunk_len as i32,
                    max_kv_len: end as i32,
                    is_pure_decode: false,
                    mtp_shifted_tokens: Vec::new(),
                    mtp_seq_slots: Vec::new(),
                    mtp_produces_output: Vec::new(),
                    engram_prefix_seeds: Vec::new(),
                    vision_inputs: Vec::new(),
                    mrope_positions: None,
                    rope_pos_deltas: Vec::new(),
                });
                let evict_ops = std::mem::take(&mut first_evict_ops);
                for tx in worker_txs {
                    if tx
                        .send(WorkerCmd::EmbedChunk {
                            step: Arc::clone(&step),
                            hicache_evict_ops: evict_ops.clone(),
                        })
                        .is_err()
                    {
                        bail!("rank worker channel closed during EmbedChunk");
                    }
                }
                let mut rank0_hidden: Option<Option<Vec<f32>>> = None;
                let mut first_err: Option<anyhow::Error> = None;
                for (rank, rx) in worker_done_rxs.iter().enumerate() {
                    match rx.recv() {
                        Ok(Ok(WorkerResult::EmbedHidden(opt))) => {
                            if rank == 0 {
                                rank0_hidden = Some(opt);
                            }
                        }
                        Ok(Ok(_)) => {
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!(
                                    "unexpected WorkerResult variant from rank {rank} during EmbedChunk"
                                ));
                            }
                        }
                        Ok(Err(e)) => {
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!(
                                    "rank {rank} failed during EmbedChunk: {e}"
                                ));
                            }
                        }
                        Err(_) => {
                            if first_err.is_none() {
                                first_err = Some(anyhow::anyhow!(
                                    "rank {rank} worker channel closed during EmbedChunk"
                                ));
                            }
                        }
                    }
                }
                if let Some(err) = first_err {
                    return Err(err);
                }
                let Some(chunk_hidden) = rank0_hidden.flatten() else {
                    bail!(
                        "embeddings_unsupported: model family {} does not support native GPU hidden-state embeddings",
                        sched_cfg.model_family.as_str()
                    );
                };
                if chunk_hidden.len() != chunk_len * hidden_size {
                    bail!(
                        "EmbedChunk hidden length mismatch: got {}, expected {}",
                        chunk_hidden.len(),
                        chunk_len * hidden_size
                    );
                }
                all_hidden.extend_from_slice(&chunk_hidden);
                start = end;
            }
            Ok(pool_and_normalize(
                &all_hidden,
                tokens.len(),
                hidden_size,
                req.pooling,
                req.dimensions,
            ))
        })();

        scheduler.free_temp_embed_seq(temp_id, gdn_slot);
        let emb = run_res?;
        out.push((emb, tokens.len()));
    }
    Ok(out)
}

/// Runs one iteration of the coordinator's sleeping idle loop. Returns `true` to keep looping,
/// or `false` when shutdown was requested.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_sleeping_iteration(
    shared: &Arc<SharedState>,
    sched_cfg: &SchedulerRebuildConfig,
    scheduler: &mut ContinuousScheduler,
    lane_pool: &mut Option<LaneWorkerPool>,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
    graph_buckets: &mut Vec<usize>,
    mtp_graph_buckets: &mut Vec<usize>,
    mtp_steps: &mut usize,
    graph_max_kv_len: &mut i32,
    seq_generated: &mut HashMap<u64, usize>,
    metrics: &mut LoopMetrics,
    is_sleeping: &mut bool,
) -> bool {
    reject_incoming_fast(shared);
    if let Some(cmd) = take_control_cmd(shared) {
        match cmd {
            ControlCmd::Wake { reply_tx } => {
                match execute_wake_workers(worker_txs, worker_done_rxs) {
                    Ok((wake_s, reports)) => {
                        if let Some(rank) = reports.iter().find(|r| {
                            r.usable_kv_blocks.saturating_mul(sched_cfg.block_size)
                                < sched_cfg.max_context
                        }) {
                            let res = execute_sleep_workers(worker_txs,worker_done_rxs).and_then(|_| {
                                bail!("rank {} can no longer fit advertised max_context={} after wake ({} KV blocks). Release device memory and retry",rank.rank,sched_cfg.max_context,rank.usable_kv_blocks)
                            });
                            let _ = reply_tx.send(res);
                            return true;
                        }
                        apply_wake_reports(
                            &reports,
                            sched_cfg,
                            scheduler,
                            graph_buckets,
                            mtp_graph_buckets,
                            mtp_steps,
                            graph_max_kv_len,
                        );
                        if let Some(pool) = lane_pool.as_mut() {
                            match recreate_lane_runners_after_wake(pool, worker_txs) {
                                Ok(true) => {}
                                Ok(false) => {
                                    if let Some(p) = lane_pool.take() {
                                        p.shutdown();
                                    }
                                    scheduler.disable_prefill_lane(
                                        "model runner did not recreate Prefill Lane after wake",
                                    );
                                }
                                Err(e) => {
                                    warn!(
                                        error = %e,
                                        "failed to recreate Prefill Lane after wake; falling back"
                                    );
                                    if let Some(p) = lane_pool.take() {
                                        p.shutdown();
                                    }
                                    scheduler.disable_prefill_lane(format!("wake failed: {e}"));
                                }
                            }
                        } else if scheduler.prefill_lane_enabled() {
                            scheduler.disable_prefill_lane("Prefill Lane pool inactive");
                        }
                        *shared.sleep_state.write() = SleepState::Awake;
                        shared.last_remaining_vram_bytes.store(0, Ordering::Release);
                        shared.sleeping.store(false, Ordering::SeqCst);
                        seq_generated.clear();
                        *is_sleeping = false;
                        metrics.publish(shared, scheduler, *mtp_steps);
                        let _ = reply_tx.send(Ok(WakeReport {
                            sleeping: false,
                            wake_s,
                        }));
                    }
                    Err(e) => {
                        let _ = reply_tx.send(Err(e));
                    }
                }
            }
            ControlCmd::Sleep { reply_tx, .. } => {
                let freed = match *shared.sleep_state.read() {
                    SleepState::Sleeping { freed_vram_bytes } => freed_vram_bytes,
                    SleepState::Awake => 0,
                };
                let rem = shared.last_remaining_vram_bytes.load(Ordering::Acquire);
                let _ = reply_tx.send(Ok(sleep_report(freed, rem)));
            }
            ControlCmd::Embed { reply_tx, .. } => {
                let _ = reply_tx.send(Err(anyhow::anyhow!(
                    "engine is currently sleeping (GPU weights released)"
                )));
            }
            ControlCmd::Pd(pd) => pd.fail("engine is currently sleeping (GPU weights released)"),
        }
        return true;
    }
    let mut inc = shared.incoming.lock();
    shared.has_incoming.store(false, Ordering::Release);
    shared.incoming_reqs.store(0, Ordering::Release);
    inc.clear();
    if shared.shutdown.load(Ordering::Acquire) {
        return false;
    }
    if !shared.has_control.load(Ordering::Acquire) {
        shared.wake.wait_for(&mut inc, Duration::from_millis(5));
        shared.has_incoming.store(false, Ordering::Release);
        shared.incoming_reqs.store(0, Ordering::Release);
        inc.clear();
    }
    true
}

/// Processes queued GPU embeddings while streams/acks are drained, and handles pending Sleep
/// drain transitions. Returns `true` if the coordinator entered Sleep and should restart the loop.
#[allow(clippy::too_many_arguments)]
pub(super) fn process_awake_controls(
    shared: &Arc<SharedState>,
    sched_cfg: &SchedulerRebuildConfig,
    scheduler: &mut ContinuousScheduler,
    lane_pool: &mut Option<LaneWorkerPool>,
    pending_controls: &mut PendingControls,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
    metrics: &mut LoopMetrics,
    mtp_steps: usize,
    is_sleeping: &mut bool,
) -> bool {
    absorb_awake_controls(shared, pending_controls);

    while let Some(front) = pending_controls.embeds.front() {
        let max_len = front.token_seqs.iter().map(Vec::len).max().unwrap_or(0);
        if (scheduler.has_work() || scheduler.has_active_lane_jobs())
            && !scheduler.can_alloc_temp_embed(max_len)
        {
            break;
        }
        if let Some(embed_req) = pending_controls.embeds.pop_front() {
            drain_any_lane_chunk(lane_pool, scheduler, metrics, shared);
            let res = execute_embed_request(
                &embed_req,
                sched_cfg,
                scheduler,
                worker_txs,
                worker_done_rxs,
            );
            let _ = embed_req.reply_tx.send(res);
            metrics.dirty = true;
        }
    }

    if let Some((deadline, _)) = pending_controls.sleep.as_ref() {
        reject_incoming_fast(shared);
        if !scheduler.has_work()
            && !scheduler.has_active_lane_jobs()
            && pending_controls.embeds.is_empty()
        {
            if let Some((_, reply_tx)) = pending_controls.sleep.take() {
                if let Some(pool) = lane_pool.as_mut()
                    && let Err(e) = pool.suspend_for_sleep()
                {
                    warn!(
                        error = %e,
                        "Prefill Lane suspend failed before Sleep; dropping lane pool"
                    );
                    if let Some(p) = lane_pool.take() {
                        p.shutdown();
                    }
                    scheduler.disable_prefill_lane(format!("suspend failed: {e}"));
                }
                shared.lane_step_tokens.store(0, Ordering::Release);
                match execute_sleep_workers(worker_txs, worker_done_rxs) {
                    Ok((freed, rem)) => {
                        *shared.sleep_state.write() = SleepState::Sleeping {
                            freed_vram_bytes: freed,
                        };
                        shared
                            .last_remaining_vram_bytes
                            .store(rem, Ordering::Release);
                        shared.sleeping.store(true, Ordering::SeqCst);
                        *is_sleeping = true;
                        metrics.publish(shared, scheduler, mtp_steps);
                        let _ = reply_tx.send(Ok(sleep_report(freed, rem)));
                    }
                    Err(e) => {
                        if let Some(pool) = lane_pool.as_mut()
                            && !matches!(
                                recreate_lane_runners_after_wake(pool, worker_txs),
                                Ok(true)
                            )
                        {
                            if let Some(p) = lane_pool.take() {
                                p.shutdown();
                            }
                            scheduler.disable_prefill_lane("Sleep failed while lane suspended");
                        }
                        shared.sleeping.store(false, Ordering::SeqCst);
                        let _ = reply_tx.send(Err(e));
                    }
                }
            }
            return true;
        } else if Instant::now() >= *deadline
            && let Some((_, reply_tx)) = pending_controls.sleep.take()
        {
            shared.sleeping.store(false, Ordering::SeqCst);
            let active = scheduler.running_count()
                + scheduler.waiting_count()
                + scheduler.lane_active_jobs();
            let _ = reply_tx.send(Err(anyhow::anyhow!(
                "sleep timed out waiting for {active} active request(s) to drain"
            )));
        }
    }
    false
}
