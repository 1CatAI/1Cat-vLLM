// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Per-Rank Same-GPU Mini-PD `LaneWorkerPool` (CUDA Green Context SM Partitions).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use onecat_models::{PrefillLaneChunkInput, PrefillLaneRunner};
use onecat_ops::{Comm, Session, SmPartition, stream_sync};
use onecat_plan::{PrefillLanePlan, PrefillLaneTier};
use tracing::info;

use super::types::SharedState;

/// Per-rank resources moved into a `LaneWorker` OS thread.
/// Field order enforces `runner` -> `part_restricted` -> `part_decode_heavy` -> `lane_comm` -> `lane_sess` drop order.
pub(super) struct LaneRankBundle {
    pub(super) rank: usize,
    pub(super) runner: Box<dyn PrefillLaneRunner>,
    pub(super) part_restricted: SmPartition,
    pub(super) part_decode_heavy: Option<SmPartition>,
    pub(super) lane_comm: Option<Comm>,
    pub(super) lane_sess: Session,
}

pub(super) enum LaneCmd {
    ExecuteChunk {
        chunk: Arc<PrefillLaneChunkInput>,
        tier: PrefillLaneTier,
    },
    Suspend,
    TakeSession,
    ReturnSession(Session),
    Resume {
        lane_sess: Session,
        runner: Box<dyn PrefillLaneRunner>,
    },
    Shutdown,
}

pub(super) enum LaneAck {
    Ok,
    Session(Session),
    Err(anyhow::Error),
}

struct InFlightLaneChunk {
    req_id: u64,
    next_computed_tokens: usize,
    tier: PrefillLaneTier,
    started_at: Instant,
    rank_done: Vec<bool>,
    first_err: Option<anyhow::Error>,
}

/// RAII pool managing one dedicated `LaneWorker` OS thread per TP rank, each bound to
/// dual CUDA Green Context `SmPartition`s (`Restricted` during active decode, `Full` when idle).
pub(super) struct LaneWorkerPool {
    plan: PrefillLanePlan,
    in_flight: Option<InFlightLaneChunk>,
    rank_txs: Vec<std_mpsc::Sender<LaneCmd>>,
    rank_rxs: Vec<std_mpsc::Receiver<LaneAck>>,
    handles: Vec<JoinHandle<()>>,
    suspended: bool,
    wake_target: Arc<OnceLock<Arc<SharedState>>>,
    pending_ranks: Arc<AtomicUsize>,
}

/// Decrements the in-flight rank counter after a lane rank posts its `LaneAck`, immediately
/// waking the coordinator condvar on the final rank (eliminating the `LaneOnly` 2 ms poll bubble).
#[inline]
pub(super) fn notify_lane_rank_done(
    pending_ranks: &AtomicUsize,
    wake_target: &OnceLock<Arc<SharedState>>,
) {
    if pending_ranks.fetch_sub(1, Ordering::AcqRel) == 1
        && let Some(shared) = wake_target.get()
    {
        // Lock `incoming` before notifying `wake` (same pattern as `push_control_cmd`) so the
        // coordinator cannot miss a wakeup between `has_ready_chunk()` and `wake.wait_for(...)`.
        let _guard = shared.incoming.lock();
        shared.wake.notify_one();
    }
}

fn record_ok_ack(
    rank: usize,
    label: &str,
    ack: std::result::Result<LaneAck, std_mpsc::RecvError>,
    first_err: &mut Option<anyhow::Error>,
) {
    match ack {
        Ok(LaneAck::Ok) => {}
        Ok(LaneAck::Err(e)) => {
            first_err.get_or_insert(e);
        }
        Ok(LaneAck::Session(_)) => {
            first_err.get_or_insert_with(|| anyhow::anyhow!("unexpected ack rank {rank} {label}"));
        }
        Err(_) => {
            first_err.get_or_insert_with(|| anyhow::anyhow!("lane rank {rank} closed ({label})"));
        }
    }
}

impl LaneWorkerPool {
    pub(super) fn start(bundles: Vec<LaneRankBundle>, plan: PrefillLanePlan) -> Result<Self> {
        let world_size = bundles.len();
        if world_size == 0 {
            bail!("LaneWorkerPool::start requires at least 1 rank");
        }
        let wake_target = Arc::new(OnceLock::new());
        let pending_ranks = Arc::new(AtomicUsize::new(0));
        let mut pool = Self {
            plan: plan.clone(),
            in_flight: None,
            rank_txs: Vec::with_capacity(world_size),
            rank_rxs: Vec::with_capacity(world_size),
            handles: Vec::with_capacity(world_size),
            suspended: false,
            wake_target: Arc::clone(&wake_target),
            pending_ranks: Arc::clone(&pending_ranks),
        };
        let mut init_rxs = Vec::with_capacity(world_size);

        for bundle in bundles {
            let rank = bundle.rank;
            let (cmd_tx, cmd_rx) = std_mpsc::channel();
            let (ack_tx, ack_rx) = std_mpsc::channel();
            let (init_tx, init_rx) = std_mpsc::channel();
            let plan_clone = plan.clone();
            let wake_clone = Arc::clone(&wake_target);
            let pending_clone = Arc::clone(&pending_ranks);
            let handle = thread::Builder::new()
                .name(format!("onecat-lane-{rank}"))
                .spawn(move || {
                    lane_worker_main(
                        bundle,
                        plan_clone,
                        init_tx,
                        cmd_rx,
                        ack_tx,
                        wake_clone,
                        pending_clone,
                    )
                })
                .with_context(|| format!("failed to spawn Prefill Lane rank {rank} thread"))?;
            pool.rank_txs.push(cmd_tx);
            pool.rank_rxs.push(ack_rx);
            pool.handles.push(handle);
            init_rxs.push((rank, init_rx));
        }

        let mut first_err: Option<anyhow::Error> = None;
        for (rank, rx) in init_rxs {
            match rx.recv() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    first_err.get_or_insert_with(|| e.context(format!("lane rank {rank} init")));
                }
                Err(_) => {
                    first_err.get_or_insert_with(|| anyhow::anyhow!("lane rank {rank} closed"));
                }
            }
        }
        if let Some(err) = first_err {
            pool.shutdown_inner();
            return Err(err);
        }
        Ok(pool)
    }

    #[inline]
    pub(super) fn attach_wake(&self, shared: Arc<SharedState>) {
        let _ = self.wake_target.set(shared);
    }

    #[inline]
    pub(super) fn has_ready_chunk(&self) -> bool {
        self.in_flight.is_some() && self.pending_ranks.load(Ordering::Acquire) == 0
    }

    #[inline]
    pub(super) fn plan(&self) -> &PrefillLanePlan {
        &self.plan
    }

    #[inline]
    pub(super) fn is_busy(&self) -> bool {
        self.in_flight.is_some()
    }

    #[inline]
    pub(super) fn in_flight_tier(&self) -> Option<PrefillLaneTier> {
        self.in_flight.as_ref().map(|s| s.tier)
    }

    fn recv_ok_acks(&self, label: &str) -> Result<()> {
        let mut first_err = None;
        for (rank, rx) in self.rank_rxs.iter().enumerate() {
            record_ok_ack(rank, label, rx.recv(), &mut first_err);
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    fn send_all(&self, label: &str, mut mk: impl FnMut() -> LaneCmd) -> Result<()> {
        for (rank, tx) in self.rank_txs.iter().enumerate() {
            if tx.send(mk()).is_err() {
                bail!("Prefill Lane rank {rank} closed during {label}");
            }
        }
        Ok(())
    }

    pub(super) fn dispatch_chunk(
        &mut self,
        req_id: u64,
        next_computed_tokens: usize,
        chunk: PrefillLaneChunkInput,
        tier: PrefillLaneTier,
    ) -> Result<()> {
        if self.suspended || self.in_flight.is_some() {
            bail!("Prefill Lane pool cannot dispatch while suspended or busy");
        }
        let shared = Arc::new(chunk);
        self.pending_ranks
            .store(self.rank_txs.len(), Ordering::Release);
        if let Err(e) = self.send_all("dispatch", || LaneCmd::ExecuteChunk {
            chunk: Arc::clone(&shared),
            tier,
        }) {
            self.pending_ranks.store(0, Ordering::Release);
            return Err(e);
        }
        self.in_flight = Some(InFlightLaneChunk {
            req_id,
            next_computed_tokens,
            tier,
            started_at: Instant::now(),
            rank_done: vec![false; self.rank_rxs.len()],
            first_err: None,
        });
        Ok(())
    }

    /// Non-blocking poll across all TP ranks; returns
    /// `Some((req_id, next_computed_tokens, elapsed_s))` once every rank synced and replied `Ok`.
    pub(super) fn try_poll_done(&mut self) -> Result<Option<(u64, usize, f64)>> {
        let Some(st) = self.in_flight.as_mut() else {
            return Ok(None);
        };
        for (rank, rx) in self.rank_rxs.iter().enumerate() {
            if st.rank_done[rank] {
                continue;
            }
            match rx.try_recv() {
                Ok(ack) => {
                    st.rank_done[rank] = true;
                    record_ok_ack(rank, "chunk", Ok(ack), &mut st.first_err);
                }
                Err(std_mpsc::TryRecvError::Empty) => {}
                Err(std_mpsc::TryRecvError::Disconnected) => {
                    st.rank_done[rank] = true;
                    record_ok_ack(rank, "chunk", Err(std_mpsc::RecvError), &mut st.first_err);
                }
            }
        }
        if !st.rank_done.iter().all(|&d| d) {
            return Ok(None);
        }
        let Some(done) = self.in_flight.take() else {
            return Ok(None);
        };
        if let Some(err) = done.first_err {
            return Err(err);
        }
        Ok(Some((
            done.req_id,
            done.next_computed_tokens,
            done.started_at.elapsed().as_secs_f64(),
        )))
    }

    /// Blocking drain for Sleep and Shutdown.
    pub(super) fn wait_in_flight(&mut self) -> Result<Option<(u64, usize, f64)>> {
        let Some(mut st) = self.in_flight.take() else {
            return Ok(None);
        };
        for (rank, rx) in self.rank_rxs.iter().enumerate() {
            if !st.rank_done[rank] {
                st.rank_done[rank] = true;
                record_ok_ack(rank, "wait", rx.recv(), &mut st.first_err);
            }
        }
        if let Some(err) = st.first_err {
            return Err(err);
        }
        Ok(Some((
            st.req_id,
            st.next_computed_tokens,
            st.started_at.elapsed().as_secs_f64(),
        )))
    }

    #[cfg(test)]
    pub(super) fn from_test_channels(
        plan: PrefillLanePlan,
        rank_txs: Vec<std_mpsc::Sender<LaneCmd>>,
        rank_rxs: Vec<std_mpsc::Receiver<LaneAck>>,
        handles: Vec<JoinHandle<()>>,
    ) -> Self {
        Self::from_test_channels_with_wake(
            plan,
            rank_txs,
            rank_rxs,
            handles,
            Arc::new(OnceLock::new()),
            Arc::new(AtomicUsize::new(0)),
        )
    }

    #[cfg(test)]
    pub(super) fn from_test_channels_with_wake(
        plan: PrefillLanePlan,
        rank_txs: Vec<std_mpsc::Sender<LaneCmd>>,
        rank_rxs: Vec<std_mpsc::Receiver<LaneAck>>,
        handles: Vec<JoinHandle<()>>,
        wake_target: Arc<OnceLock<Arc<SharedState>>>,
        pending_ranks: Arc<AtomicUsize>,
    ) -> Self {
        Self {
            plan,
            in_flight: None,
            rank_txs,
            rank_rxs,
            handles,
            suspended: false,
            wake_target,
            pending_ranks,
        }
    }

    /// Drains any in-flight chunk and drops every rank's `PrefillLaneRunner` so all shared `Arc`
    /// refs to weights/KV/GDN drop BEFORE Main Path `WorkerCmd::Sleep`.
    pub(super) fn suspend_for_sleep(&mut self) -> Result<()> {
        let _ = self.wait_in_flight()?;
        if self.suspended {
            return Ok(());
        }
        self.send_all("suspend", || LaneCmd::Suspend)?;
        self.suspended = true;
        self.recv_ok_acks("suspend")
    }

    pub(super) fn take_sessions(&mut self) -> Result<Vec<Session>> {
        self.send_all("take_sessions", || LaneCmd::TakeSession)?;
        let mut taken: Vec<(usize, Session)> = Vec::with_capacity(self.rank_rxs.len());
        let mut first_err: Option<anyhow::Error> = None;
        for (rank, rx) in self.rank_rxs.iter().enumerate() {
            match rx.recv() {
                Ok(LaneAck::Session(s)) => taken.push((rank, s)),
                Ok(LaneAck::Err(e)) => {
                    first_err.get_or_insert(e);
                }
                Ok(LaneAck::Ok) | Err(_) => {
                    first_err
                        .get_or_insert_with(|| anyhow::anyhow!("lane rank {rank} take_sessions"));
                }
            }
        }
        if let Some(err) = first_err {
            for (rank, sess) in taken {
                let _ = self.rank_txs[rank].send(LaneCmd::ReturnSession(sess));
                let _ = self.rank_rxs[rank].recv();
            }
            return Err(err);
        }
        taken.sort_by_key(|(rank, _)| *rank);
        Ok(taken.into_iter().map(|(_, s)| s).collect())
    }

    pub(super) fn return_sessions(&mut self, sessions: Vec<Session>) {
        for (rank, sess) in sessions.into_iter().enumerate() {
            if let Some(tx) = self.rank_txs.get(rank)
                && tx.send(LaneCmd::ReturnSession(sess)).is_ok()
                && let Some(rx) = self.rank_rxs.get(rank)
            {
                let _ = rx.recv();
            }
        }
    }

    pub(super) fn resume_after_wake(
        &mut self,
        sessions: Vec<Session>,
        runners: Vec<Box<dyn PrefillLaneRunner>>,
    ) -> Result<()> {
        if sessions.len() != self.rank_txs.len() || runners.len() != self.rank_txs.len() {
            self.return_sessions(sessions);
            bail!("Prefill Lane resume rank mismatch");
        }
        for (rank, (lane_sess, runner)) in sessions.into_iter().zip(runners).enumerate() {
            if self.rank_txs[rank]
                .send(LaneCmd::Resume { lane_sess, runner })
                .is_err()
            {
                bail!("Prefill Lane rank {rank} closed during resume");
            }
        }
        self.recv_ok_acks("resume")?;
        self.suspended = false;
        Ok(())
    }

    fn shutdown_inner(&mut self) {
        if self.handles.is_empty() {
            return;
        }
        if self.in_flight.is_some() {
            let _ = self.wait_in_flight();
        }
        for tx in &self.rank_txs {
            let _ = tx.send(LaneCmd::Shutdown);
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        self.rank_txs.clear();
        self.rank_rxs.clear();
    }

    pub(super) fn shutdown(mut self) {
        self.shutdown_inner();
    }
}

impl Drop for LaneWorkerPool {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

fn sync_and_drop_lane_runner(
    part_restricted: &SmPartition,
    part_decode_heavy: Option<&SmPartition>,
    part_full: &SmPartition,
    runner: &mut Option<Box<dyn PrefillLaneRunner>>,
    lane_sess: &Option<Session>,
) {
    let _ = part_restricted.sync();
    if let Some(pb) = part_decode_heavy {
        let _ = pb.sync();
    }
    let _ = part_full.sync();
    *runner = None;
    if let Some(sess) = lane_sess {
        let _ = sess.sync();
    }
}

fn lane_worker_main(
    bundle: LaneRankBundle,
    plan: PrefillLanePlan,
    init_tx: std_mpsc::Sender<Result<()>>,
    cmd_rx: std_mpsc::Receiver<LaneCmd>,
    ack_tx: std_mpsc::Sender<LaneAck>,
    wake_target: Arc<OnceLock<Arc<SharedState>>>,
    pending_ranks: Arc<AtomicUsize>,
) {
    let LaneRankBundle {
        rank,
        mut runner,
        part_restricted,
        part_decode_heavy,
        lane_comm,
        lane_sess,
    } = bundle;
    let init_res = (|| -> Result<SmPartition> {
        lane_sess.bind_thread()?;
        let lane_init_stream = lane_sess.compute_stream();
        runner.warmup_lane(&lane_sess, lane_comm.as_ref(), lane_init_stream)?;
        stream_sync(lane_init_stream)?;
        let part_full = SmPartition::whole_gpu(&lane_sess)?;
        if rank == 0 {
            if let (Ok(ri), Ok(fi)) = (part_restricted.info(), part_full.info()) {
                let profile_b = part_decode_heavy
                    .as_ref()
                    .and_then(|p| p.info().ok())
                    .map_or_else(
                        || "none".to_string(),
                        |bi| format!("{}P/{}D", bi.granted_sms, bi.total_sms - bi.granted_sms),
                    );
                info!(
                    rank,
                    device_id = ri.device_id,
                    profile_a = format_args!("{}P/{}D", ri.granted_sms, ri.total_sms - ri.granted_sms),
                    profile_b = %profile_b,
                    full_sms = format_args!("{}/{}", fi.granted_sms, fi.total_sms),
                    green_ctx_active = ri.green_ctx_active,
                    driver_version = ri.driver_version,
                    "Same-GPU Mini-PD v2 Dual-Profile hardware-disjoint SM partitions ready"
                );
            } else {
                info!(
                    rank,
                    restricted_sms = plan.restricted_sms,
                    decode_heavy_sms = plan.decode_heavy_sms,
                    full_sms = plan.full_sms,
                    "Same-GPU Mini-PD v2 hardware-disjoint SM partitions ready"
                );
            }
        }
        Ok(part_full)
    })();

    let part_full = match init_res {
        Ok(pf) if init_tx.send(Ok(())).is_ok() => pf,
        Ok(pf) => {
            drop((
                runner,
                part_restricted,
                part_decode_heavy,
                pf,
                lane_comm,
                lane_sess,
            ));
            return;
        }
        Err(e) => {
            let _ = init_tx.send(Err(e));
            drop((
                runner,
                part_restricted,
                part_decode_heavy,
                lane_comm,
                lane_sess,
            ));
            return;
        }
    };

    let (mut lane_sess, mut runner) = (Some(lane_sess), Some(runner));
    while let Ok(cmd) = cmd_rx.recv() {
        let is_chunk = matches!(cmd, LaneCmd::ExecuteChunk { .. });
        let ack = match cmd {
            LaneCmd::ExecuteChunk { chunk, tier } => match (lane_sess.as_ref(), runner.as_mut()) {
                (Some(sess), Some(r)) => {
                    let stream = match tier {
                        PrefillLaneTier::Full => part_full.stream(),
                        PrefillLaneTier::Restricted => part_restricted.stream(),
                        PrefillLaneTier::RestrictedDecodeHeavy => part_decode_heavy
                            .as_ref()
                            .map_or_else(|| part_restricted.stream(), SmPartition::stream),
                    };
                    r.execute_lane_chunk(sess, lane_comm.as_ref(), &chunk, stream)
                        .and_then(|()| stream_sync(stream).map_err(anyhow::Error::from))
                        .map_or_else(LaneAck::Err, |()| LaneAck::Ok)
                }
                _ => LaneAck::Err(anyhow::anyhow!("Prefill Lane rank {rank} is suspended")),
            },
            LaneCmd::Suspend => {
                sync_and_drop_lane_runner(
                    &part_restricted,
                    part_decode_heavy.as_ref(),
                    &part_full,
                    &mut runner,
                    &lane_sess,
                );
                LaneAck::Ok
            }
            LaneCmd::TakeSession => lane_sess.take().map_or_else(
                || LaneAck::Err(anyhow::anyhow!("lane rank {rank} session missing")),
                LaneAck::Session,
            ),
            LaneCmd::ReturnSession(s) => {
                lane_sess = Some(s);
                LaneAck::Ok
            }
            LaneCmd::Resume {
                lane_sess: s,
                runner: mut r,
            } => {
                let res = (|| -> Result<()> {
                    s.bind_thread()?;
                    let lane_init_stream = s.compute_stream();
                    r.warmup_lane(&s, lane_comm.as_ref(), lane_init_stream)?;
                    stream_sync(lane_init_stream)?;
                    Ok(())
                })();
                lane_sess = Some(s);
                runner = Some(r);
                res.map_or_else(LaneAck::Err, |()| LaneAck::Ok)
            }
            LaneCmd::Shutdown => {
                sync_and_drop_lane_runner(
                    &part_restricted,
                    part_decode_heavy.as_ref(),
                    &part_full,
                    &mut runner,
                    &lane_sess,
                );
                break;
            }
        };
        let send_ok = ack_tx.send(ack).is_ok();
        if is_chunk {
            notify_lane_rank_done(&pending_ranks, &wake_target);
        }
        if !send_ok {
            break;
        }
    }
    // Explicit CUDA resource drop order (tuple drops left-to-right):
    // runner -> partitions -> comm -> session.
    drop((
        runner,
        part_restricted,
        part_decode_heavy,
        part_full,
        lane_comm,
        lane_sess,
    ));
}
