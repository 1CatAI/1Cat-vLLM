// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Single-Node Step/MTP Dispatch, Lookahead Planning & Standard Step Commit.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};
use std::time::{Duration, Instant};

use anyhow::Result;
use onecat_models::{CANCEL_PACER_MIN_TOKENS, MtpSyncInput, SpecGpuTiming, StepCancelGate};
#[cfg(test)]
use tokenizers::Tokenizer;
use tracing::error;

use crate::request::TokenLogprobInfo;
use crate::scheduler::{ContinuousScheduler, DeferredToken, ScheduledStep, ScheduledWork};
use crate::tokenizer::TokenizerDecode;

use super::single_node_control::{Rank0TokenReply, recv_rank0_tokens};
use super::types::{
    BtRecyclePool, LookaheadPlan, LoopMetrics, MtpRoundDispatch, SchedulerRebuildConfig,
    SharedState, StepDispatch, WorkerCmd, WorkerResult,
};

const PREFILL_CANCEL_POLL_INTERVAL: Duration = Duration::from_millis(2);
// Long enough for immediate reconnect retries carrying 10K-32K prompts to complete HTTP ingress
// + CPU tokenization (~35-60ms) before an idle cancelled prefill aborts, while unrelated waiting
// requests (`has_unrelated`) and sleep/shutdown still fire `gate_flag` immediately at 0ms.
const PREFILL_RECONNECT_GRACE: Duration = Duration::from_millis(120);

pub(super) struct InFlightWork {
    pub(super) work: ScheduledWork,
    pub(super) bucket: Option<usize>,
    pub(super) lookahead_armed: bool,
    pub(super) on_primary: bool,
    pub(super) started_at: Instant,
    pub(super) cancel_gate_flag: Option<Arc<AtomicBool>>,
}

pub(super) struct LookaheadCtx<'a> {
    pub(super) sched_cfg: &'a SchedulerRebuildConfig,
    pub(super) scheduler: &'a ContinuousScheduler,
    pub(super) shared: &'a SharedState,
    pub(super) seq_generated: &'a HashMap<u64, usize>,
    /// `(graph_max_kv_len, mtp_steps, control_pending)`
    pub(super) limits: (i32, usize, bool),
}

pub(super) fn broadcast_cmd(
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    label: &str,
    mut make: impl FnMut() -> WorkerCmd,
) -> bool {
    for tx in worker_txs {
        if tx.send(make()).is_err() {
            error!(label, "rank worker channel disconnected");
            return false;
        }
    }
    true
}

pub(super) fn plan_lookahead(
    scheduled: &ScheduledStep,
    graph_bucket: Option<usize>,
    all_pure_greedy: bool,
    ctx: &LookaheadCtx<'_>,
) -> Option<LookaheadPlan> {
    let bucket = graph_bucket?;
    let (graph_max_kv_len, mtp_steps, control_pending) = ctx.limits;
    let bs = ctx.sched_cfg.block_size as i32;
    if !ctx.sched_cfg.model_family.supports_decode_lookahead()
        || bs <= 1
        || mtp_steps > 0
        || !scheduled.input.is_pure_decode
        || !all_pure_greedy
        || scheduled.needs_sync_detok()
        || !scheduled.restore_gdn_copies.is_empty()
        || !scheduled.save_gdn_copies.is_empty()
        || !scheduled.hicache_evict_ops.is_empty()
        || !scheduled.hicache_prefetch_ops.is_empty()
        || scheduled.input.max_kv_len + 1 > graph_max_kv_len
        || ctx.scheduler.running_count() != scheduled.seqs.len()
        || ctx.scheduler.waiting_count() > 0
        || ctx.scheduler.has_active_lane_jobs()
        || control_pending
        || ctx.shared.has_incoming.load(Ordering::Acquire)
        || ctx.shared.has_control.load(Ordering::Acquire)
        || ctx.shared.shutdown.load(Ordering::Acquire)
    {
        return None;
    }
    for (i, meta) in scheduled.seqs.iter().enumerate() {
        // Use physical `seq_lens[i]` (NOT RoPE `positions[i]`) so VLM `mrope_position_delta != 0`
        // never miscalculates KV block boundaries or `max_context` limits!
        let seq_len = scheduled.input.seq_lens.get(i).copied()?;
        if seq_len <= 0 || seq_len % bs == 0 || (seq_len as usize) + 2 > ctx.sched_cfg.max_context {
            return None;
        }
        let gen_count = *ctx.seq_generated.get(&meta.seq_id)?;
        if meta.sampling.max_tokens.saturating_sub(gen_count) < 2 {
            return None;
        }
    }
    Some(LookaheadPlan { bucket })
}

pub(super) fn commit_standard_step<T: TokenizerDecode + ?Sized>(
    scheduler: &mut ContinuousScheduler,
    scheduled: &ScheduledStep,
    sampled_tokens: &[i32],
    step_logprobs: Option<&[Option<TokenLogprobInfo>]>,
    tokenizer: &T,
    state: (
        &mut Vec<DeferredToken>,
        &mut HashMap<u64, usize>,
        &mut LoopMetrics,
    ),
    step_s: f64,
) {
    let (pending_emissions, seq_generated, metrics) = state;
    let commit_stats = if scheduled.needs_sync_detok() {
        let cs = scheduler.commit_step_with_logprobs(
            scheduled,
            sampled_tokens,
            step_logprobs,
            tokenizer,
        );
        for meta in &scheduled.seqs {
            match scheduler.active_generated_len(meta.seq_id) {
                Some(gen_len) => {
                    seq_generated.insert(meta.seq_id, gen_len);
                }
                None => {
                    seq_generated.remove(&meta.seq_id);
                }
            }
        }
        cs
    } else {
        let (cs, deferred) =
            scheduler.commit_step_fast_with_logprobs(scheduled, sampled_tokens, step_logprobs);
        for d in &deferred {
            if d.finish_reason.is_some() {
                seq_generated.remove(&d.seq_id);
            } else {
                seq_generated.insert(d.seq_id, d.completion_tokens);
            }
        }
        if !scheduled.input.is_pure_decode {
            for meta in &scheduled.seqs {
                if scheduler.active_generated_len(meta.seq_id).is_none() {
                    seq_generated.remove(&meta.seq_id);
                }
            }
        }
        pending_emissions.extend(deferred);
        cs
    };
    metrics.total_prompt_tokens += commit_stats.prefill_tokens as u64;
    metrics.total_completion_tokens += commit_stats.decode_tokens as u64;
    if commit_stats.prefill_tokens == 0 && commit_stats.decode_tokens > 0 {
        let wall_us = (step_s.max(0.0) * 1_000_000.0).round() as u64;
        metrics.spec.record_regular_decode_step(
            scheduled.seqs.len(),
            commit_stats.decode_tokens,
            wall_us,
        );
    }
    if step_s > 0.0 {
        let step_us = (step_s.max(0.0) * 1_000_000.0).round() as u64;
        scheduler.observe_step_timing(scheduled.input.is_pure_decode, step_us);
        if commit_stats.prefill_tokens > 0 {
            metrics.last_prefill_tps = commit_stats.prefill_tokens as f64 / step_s;
            scheduler.observe_prefill(commit_stats.prefill_tokens, step_s);
        }
        if commit_stats.decode_tokens > 0 {
            metrics.last_decode_tps = commit_stats.decode_tokens as f64 / step_s;
        }
    }
    metrics.dirty = true;
}

/// Waits for rank-0 tokens from a standard step. For cancelable long prefill steps, monitors
/// cancellation + incoming prefix-matching retries so an immediate identical-prefix retry adopts
/// the in-flight chunk instead of discarding completed layers, while unrelated waiting requests
/// or abandoned prefills abort cleanly.
pub(super) fn recv_rank0_tokens_with_adoption(
    rx: &std_mpsc::Receiver<Result<WorkerResult>>,
    scheduled: &ScheduledStep,
    cancel_gate_flag: Option<&Arc<AtomicBool>>,
    scheduler: &ContinuousScheduler,
    shared: &SharedState,
    sleep_pending: bool,
) -> Option<Option<Rank0TokenReply>> {
    let Some(gate_flag) = cancel_gate_flag else {
        return recv_rank0_tokens(rx);
    };
    let mut cancelled_since: Option<Instant> = None;
    loop {
        match rx.recv_timeout(PREFILL_CANCEL_POLL_INTERVAL) {
            Ok(Ok(WorkerResult::Tokens {
                tokens,
                logprobs,
                lookahead_launched,
            })) => return Some(Some((tokens, logprobs, lookahead_launched))),
            Ok(Ok(WorkerResult::Aborted)) => return Some(None),
            Ok(Err(e)) => {
                error!(rank = 0, error = %e, "rank 0 worker step execution failed");
                return None;
            }
            Ok(Ok(_)) | Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                error!(
                    rank = 0,
                    "rank 0 worker channel closed or unexpected variant"
                );
                return None;
            }
            Err(std_mpsc::RecvTimeoutError::Timeout) => {
                if gate_flag.load(Ordering::Acquire) {
                    continue;
                }
                if !scheduler.all_step_seqs_cancelled(scheduled) {
                    cancelled_since = None;
                    continue;
                }
                if sleep_pending
                    || shared.sleeping.load(Ordering::Acquire)
                    || shared.shutdown.load(Ordering::Acquire)
                {
                    gate_flag.store(true, Ordering::Release);
                    continue;
                }
                let (has_reusable, has_adopter, has_unrelated) = {
                    let inc = shared.incoming.lock();
                    scheduler.classify_inflight_prefill_waiters(scheduled, &inc)
                };
                if has_adopter {
                    cancelled_since = None;
                } else if !has_reusable || has_unrelated {
                    gate_flag.store(true, Ordering::Release);
                } else {
                    let since = *cancelled_since.get_or_insert_with(Instant::now);
                    if since.elapsed() >= PREFILL_RECONNECT_GRACE {
                        gate_flag.store(true, Ordering::Release);
                    }
                }
            }
        }
    }
}

fn pick_bucket(buckets: &[usize], num_seqs: i32, kv_len: i32, max_kv: i32) -> Option<usize> {
    (kv_len <= max_kv).then(|| {
        buckets
            .iter()
            .copied()
            .find(|&cap| cap >= num_seqs as usize)
    })?
}

pub(super) struct DispatchOpts {
    pub(super) use_restricted_stream: bool,
    pub(super) prev_sync: Option<Arc<MtpSyncInput>>,
    pub(super) bt_recycle: Option<BtRecyclePool>,
}

pub(super) struct Rank0MtpReply {
    pub(super) drafts: Vec<i32>,
    pub(super) verify: Vec<i32>,
    pub(super) accepted_counts: Option<Vec<i32>>,
    pub(super) logprobs: Option<Vec<Option<TokenLogprobInfo>>>,
    pub(super) gpu_timing: Option<SpecGpuTiming>,
    pub(super) sync_launched_in_round: bool,
}

impl Drop for MtpRoundDispatch {
    fn drop(&mut self) {
        if let Some(ref pool) = self.bt_recycle {
            let mut bt = std::mem::take(&mut self.round.block_table);
            if bt.capacity() >= 1024 {
                bt.clear();
                let mut q = pool.lock();
                if q.len() < 4 {
                    q.push(bt);
                }
            }
        }
    }
}

pub(super) fn dispatch_work(
    work: ScheduledWork,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    graph_buckets: &[usize],
    mtp_graph_buckets: &[usize],
    la_ctx: &LookaheadCtx<'_>,
    opts: DispatchOpts,
) -> Option<InFlightWork> {
    let use_restricted_stream = opts.use_restricted_stream;
    let max_kv = la_ctx.limits.0;
    match work {
        ScheduledWork::Standard(scheduled) => {
            debug_assert!(opts.prev_sync.is_none());
            let inp = &scheduled.input;
            let graph_bucket = if inp.is_pure_decode && inp.lora_adapter_ids.is_empty() {
                pick_bucket(graph_buckets, inp.num_seqs, inp.max_kv_len, max_kv)
            } else {
                None
            };
            let sampling: Vec<_> = scheduled.seqs.iter().map(|s| s.sampling.clone()).collect();
            let has_masks = scheduled.seqs.iter().any(|s| s.token_mask.is_some());
            let token_masks = if has_masks {
                scheduled
                    .seqs
                    .iter()
                    .map(|s| {
                        s.token_mask
                            .as_ref()
                            .map(|m| (Arc::clone(m), s.generated_prefix.clone()))
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let all_pure_greedy = sampling.iter().all(|s| s.is_pure_greedy()) && !has_masks;
            let seeds = if all_pure_greedy {
                Vec::new()
            } else {
                scheduled.seqs.iter().map(|s| s.seed).collect()
            };
            let lookahead = plan_lookahead(&scheduled, graph_bucket, all_pure_greedy, la_ctx);
            let (cancel_gate, cancel_gate_flag) = if !inp.is_pure_decode
                && graph_bucket.is_none()
                && inp.num_tokens >= CANCEL_PACER_MIN_TOKENS
            {
                let gate_flag = Arc::new(AtomicBool::new(false));
                let gate = StepCancelGate::new(worker_txs.len(), vec![Arc::clone(&gate_flag)])
                    .map(Arc::new);
                let flag = gate.is_some().then_some(gate_flag);
                (gate, flag)
            } else {
                (None, None)
            };
            let step_tokens = inp.num_tokens.max(0) as usize;
            let dispatch = Arc::new(StepDispatch {
                input: scheduled.input.clone(),
                graph_bucket,
                lookahead,
                sampling,
                penalty_csr: scheduled.penalty_csr.clone(),
                all_pure_greedy,
                seeds,
                restore_gdn_copies: scheduled.restore_gdn_copies.clone(),
                save_gdn_copies: scheduled.save_gdn_copies.clone(),
                released_gdn_slots: scheduled.released_gdn_slots.clone(),
                hicache_evict_ops: scheduled.hicache_evict_ops.clone(),
                hicache_prefetch_ops: scheduled.hicache_prefetch_ops.clone(),
                ngram_prefix_seeds: scheduled.ngram_prefix_seeds.clone(),
                token_masks,
                use_restricted_stream,
                cancel_gate,
            });
            let started_at = Instant::now();
            la_ctx
                .shared
                .gpu_step_tokens
                .store(step_tokens, Ordering::Release);
            if !broadcast_cmd(worker_txs, "Step", || {
                WorkerCmd::Step(Arc::clone(&dispatch))
            }) {
                la_ctx.shared.gpu_step_tokens.store(0, Ordering::Release);
                return None;
            }
            Some(InFlightWork {
                work: ScheduledWork::Standard(scheduled),
                bucket: graph_bucket,
                lookahead_armed: lookahead.is_some(),
                on_primary: !use_restricted_stream,
                started_at,
                cancel_gate_flag,
            })
        }
        ScheduledWork::MtpRound(mut scheduled_mtp) => {
            let mtp_bucket = pick_bucket(
                mtp_graph_buckets,
                scheduled_mtp.round.num_seqs,
                scheduled_mtp.round.max_kv_len,
                max_kv,
            );
            // Move worker-only Vecs (especially 32 KiB-512 KiB `block_table` at 128K-256K ctx)
            // directly into `MtpRoundDispatch` with zero heap clone while keeping coordinator-side
            // commit & cost-model fields intact on `scheduled_mtp`.
            let draft_sampling = if scheduled_mtp.all_pure_greedy {
                Vec::new()
            } else {
                scheduled_mtp
                    .sampling
                    .iter()
                    .zip(&scheduled_mtp.seeds)
                    .map(|(sp, &seed)| onecat_models::DraftSamplingSpec {
                        temperature: sp.temperature,
                        top_p: sp.top_p,
                        top_k: sp.top_k,
                        min_p: sp.min_p,
                        seed,
                    })
                    .collect()
            };
            let round_for_workers = onecat_models::MtpRoundInput {
                num_seqs: scheduled_mtp.round.num_seqs,
                mtp_steps: scheduled_mtp.round.mtp_steps,
                last_accepted_tokens: std::mem::take(&mut scheduled_mtp.round.last_accepted_tokens),
                base_kv_lens: scheduled_mtp.round.base_kv_lens.clone(),
                verify_slot_mapping: std::mem::take(&mut scheduled_mtp.round.verify_slot_mapping),
                block_table: std::mem::take(&mut scheduled_mtp.round.block_table),
                max_blocks_per_seq: scheduled_mtp.round.max_blocks_per_seq,
                max_kv_len: scheduled_mtp.round.max_kv_len,
                state_slots: std::mem::take(&mut scheduled_mtp.round.state_slots),
                out_state_slots: scheduled_mtp.round.out_state_slots.clone(),
                mtp_seq_slots: std::mem::take(&mut scheduled_mtp.round.mtp_seq_slots),
                materialize_logits: scheduled_mtp.round.materialize_logits,
                sampled_topk_only: scheduled_mtp.round.sampled_topk_only,
                rope_pos_deltas: std::mem::take(&mut scheduled_mtp.round.rope_pos_deltas),
                // Cloned (<= 64 x 7 ids): commit compares it with the drafts the workers verified.
                external_drafts: scheduled_mtp.round.external_drafts.clone(),
                draft_sampling,
            };
            let dispatch = Arc::new(MtpRoundDispatch {
                round: round_for_workers,
                bucket: mtp_bucket,
                sampling: std::mem::take(&mut scheduled_mtp.sampling),
                penalty_csr: scheduled_mtp.penalty_csr.take(),
                token_masks: scheduled_mtp.token_masks.clone(),
                all_pure_greedy: scheduled_mtp.all_pure_greedy,
                seeds: std::mem::take(&mut scheduled_mtp.seeds),
                released_gdn_slots: std::mem::take(&mut scheduled_mtp.released_gdn_slots),
                hicache_evict_ops: scheduled_mtp.hicache_evict_ops.clone(),
                hicache_prefetch_ops: scheduled_mtp.hicache_prefetch_ops.clone(),
                use_restricted_stream,
                record_gpu_timing: la_ctx
                    .shared
                    .spec_gpu_timing_enabled
                    .load(Ordering::Relaxed),
                prev_sync: opts.prev_sync,
                bt_recycle: opts.bt_recycle,
            });
            let started_at = Instant::now();
            let mtp_tokens = (scheduled_mtp.round.num_seqs.max(0) as usize)
                * (scheduled_mtp.round.mtp_steps.max(0) as usize + 1);
            la_ctx
                .shared
                .gpu_step_tokens
                .store(mtp_tokens, Ordering::Release);
            if !broadcast_cmd(worker_txs, "MtpRound", || {
                WorkerCmd::MtpRound(Arc::clone(&dispatch))
            }) {
                la_ctx.shared.gpu_step_tokens.store(0, Ordering::Release);
                return None;
            }
            Some(InFlightWork {
                work: ScheduledWork::MtpRound(scheduled_mtp),
                bucket: mtp_bucket,
                lookahead_armed: false,
                on_primary: !use_restricted_stream,
                started_at,
                cancel_gate_flag: None,
            })
        }
    }
}

const PACE_MIN_US: f64 = 1_500.0;
const PACE_MAX_US: f64 = 50_000.0;
const WORKER_IMMEDIATE_SPIN_US: u64 = 350;

/// Predictive `recv_timeout` + bounded tail-spin pacer for steady-state speculative decode rounds.
/// Sleeps in the OS kernel for ~93% of the expected round duration (waking immediately on early
/// arrivals), then polls briefly across the predicted arrival window to eliminate dual-socket
/// `futex` + C-state wakeup skew while keeping idle and long-prefill CPU usage at 0%.
#[derive(Default)]
pub(super) struct RoundWakePacer {
    ema_us: f64,
    samples: u32,
}

impl RoundWakePacer {
    #[inline]
    pub(super) fn reset(&mut self) {
        self.ema_us = 0.0;
        self.samples = 0;
    }

    #[inline]
    pub(super) fn observe(&mut self, dur_us: f64) {
        if !dur_us.is_finite() || dur_us <= 0.0 {
            return;
        }
        if self.samples == 0 || dur_us < self.ema_us * 0.5 || dur_us > self.ema_us * 1.5 {
            self.ema_us = dur_us;
        } else {
            self.ema_us = self.ema_us * 0.70 + dur_us * 0.30;
        }
        self.samples = self.samples.saturating_add(1);
    }

    pub(super) fn recv_paced<T>(
        &self,
        rx: &std_mpsc::Receiver<T>,
        elapsed_us: u64,
        immediate_spin: bool,
    ) -> std::result::Result<T, std_mpsc::RecvError> {
        match rx.try_recv() {
            Ok(v) => return Ok(v),
            Err(std_mpsc::TryRecvError::Disconnected) => return Err(std_mpsc::RecvError),
            Err(std_mpsc::TryRecvError::Empty) => {}
        }
        if self.samples >= 2 && (PACE_MIN_US..=PACE_MAX_US).contains(&self.ema_us) {
            let lead_us = (self.ema_us * 0.06).clamp(350.0, 600.0) as u64;
            let target_us = self.ema_us as u64;
            let sleep_us = target_us.saturating_sub(elapsed_us.saturating_add(lead_us));
            if sleep_us >= 150 {
                match rx.recv_timeout(Duration::from_micros(sleep_us)) {
                    Ok(v) => return Ok(v),
                    Err(std_mpsc::RecvTimeoutError::Disconnected) => {
                        return Err(std_mpsc::RecvError);
                    }
                    Err(std_mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
            return spin_then_recv(rx, lead_us + 250);
        }
        if immediate_spin {
            return spin_then_recv(rx, WORKER_IMMEDIATE_SPIN_US);
        }
        rx.recv()
    }
}

fn spin_then_recv<T>(
    rx: &std_mpsc::Receiver<T>,
    spin_us: u64,
) -> std::result::Result<T, std_mpsc::RecvError> {
    let deadline = Instant::now() + Duration::from_micros(spin_us);
    loop {
        for _ in 0..64 {
            match rx.try_recv() {
                Ok(v) => return Ok(v),
                Err(std_mpsc::TryRecvError::Disconnected) => return Err(std_mpsc::RecvError),
                Err(std_mpsc::TryRecvError::Empty) => std::hint::spin_loop(),
            }
        }
        if Instant::now() >= deadline {
            break;
        }
    }
    rx.recv()
}

pub(super) fn recv_rank0_mtp_round_paced(
    rx: &std_mpsc::Receiver<Result<WorkerResult>>,
    pacer: &RoundWakePacer,
    started_at: Instant,
) -> Option<Rank0MtpReply> {
    let elapsed_us = started_at.elapsed().as_micros() as u64;
    match pacer.recv_paced(rx, elapsed_us, false) {
        Ok(Ok(WorkerResult::MtpRound {
            drafts,
            verify,
            accepted_counts,
            logprobs,
            gpu_timing,
            sync_launched_in_round,
        })) => Some(Rank0MtpReply {
            drafts,
            verify,
            accepted_counts,
            logprobs,
            gpu_timing,
            sync_launched_in_round,
        }),
        Ok(Err(e)) => {
            error!(rank = 0, error = %e, "rank 0 worker MTP round failed");
            None
        }
        Ok(Ok(_)) => {
            error!(
                rank = 0,
                "rank 0 worker returned unexpected variant for MTP round"
            );
            None
        }
        Err(_) => {
            error!(
                rank = 0,
                "rank 0 worker channel disconnected during MTP round"
            );
            None
        }
    }
}

/// Per-rank command receiver combining immediate post-step polling (`<= 350 us`) with predictive
/// tail-spin pacing for asynchronous multi-GPU `MtpRound` ranks (where non-zero TP ranks return
/// before GPU completion and would otherwise sleep in `futex` across the entire decode round).
pub(super) struct WorkerCmdPacer {
    multi_gpu: bool,
    spin_next: bool,
    prev_was_mtp_round: bool,
    mtp_wait: RoundWakePacer,
}

impl WorkerCmdPacer {
    #[inline]
    pub(super) fn new(multi_gpu: bool) -> Self {
        Self {
            multi_gpu,
            spin_next: false,
            prev_was_mtp_round: false,
            mtp_wait: RoundWakePacer::default(),
        }
    }

    pub(super) fn recv(
        &mut self,
        cmd_rx: &std_mpsc::Receiver<WorkerCmd>,
    ) -> std::result::Result<WorkerCmd, std_mpsc::RecvError> {
        let wait_t0 = (self.multi_gpu && self.prev_was_mtp_round).then(Instant::now);
        let cmd = if self.multi_gpu && self.prev_was_mtp_round {
            self.mtp_wait.recv_paced(cmd_rx, 0, true)?
        } else if self.spin_next {
            spin_then_recv(cmd_rx, WORKER_IMMEDIATE_SPIN_US)?
        } else {
            cmd_rx.recv()?
        };
        if let Some(t0) = wait_t0 {
            if matches!(cmd, WorkerCmd::MtpRound(_) | WorkerCmd::MtpSync { .. }) {
                self.mtp_wait.observe(t0.elapsed().as_micros() as f64);
            } else {
                self.mtp_wait.reset();
            }
        } else if !matches!(cmd, WorkerCmd::MtpRound(_) | WorkerCmd::MtpSync { .. }) {
            self.mtp_wait.reset();
        }
        self.prev_was_mtp_round = matches!(cmd, WorkerCmd::MtpRound(_));
        self.spin_next = matches!(
            cmd,
            WorkerCmd::Step(_)
                | WorkerCmd::ContinueLookahead { .. }
                | WorkerCmd::MtpRound(_)
                | WorkerCmd::MtpSync { .. }
        );
        Ok(cmd)
    }
}

#[cfg(test)]
#[path = "single_node_dispatch_tests.rs"]
mod tests;
