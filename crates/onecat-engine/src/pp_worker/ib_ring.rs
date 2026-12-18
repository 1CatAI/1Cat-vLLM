// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Full-Duplex PP4 IB Link Comms, Double-Buffered [2] Ring & Async IB Recv Worker.

use std::sync::{Arc, Condvar, Mutex, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result, bail};
use onecat_models::deepseek_v41::PP_RING_SLOTS;
use onecat_ops::comm as ops_comm;
use onecat_ops::{
    Comm, DeviceMutPtr, Event, ONECAT_NCCL_ID_BYTES, OnecatStream, Session, Stream, stream_sync,
    stream_wait_event,
};

/// Pure-Rust double-buffered `[2]` slot rotation tracker (unit-testable without GPU).
#[derive(Debug, Default, Clone)]
pub(super) struct PpRingSlotTracker {
    #[allow(dead_code)]
    recv_gen: u64,
    send_gen: u64,
    #[allow(dead_code)]
    active_recv: [Option<u64>; PP_RING_SLOTS],
    #[allow(dead_code)]
    active_send: [Option<u64>; PP_RING_SLOTS],
}

impl PpRingSlotTracker {
    /// Reserves the next `[2]` async recv slot and returns `(slot, needs_wait_prev_slot)`.
    #[allow(dead_code)]
    pub(super) fn next_recv_slot(&mut self) -> (usize, bool) {
        let cur = self.recv_gen;
        let slot = (cur as usize) & 1;
        let wait_prev = cur >= (PP_RING_SLOTS as u64);
        self.active_recv[slot] = Some(cur);
        self.recv_gen = cur.wrapping_add(1);
        (slot, wait_prev)
    }

    /// Reserves the next `[2]` async send slot and returns `(slot, needs_wait_prev_slot)`.
    pub(super) fn next_send_slot(&mut self) -> (usize, bool) {
        let cur = self.send_gen;
        let slot = (cur as usize) & 1;
        let wait_prev = cur >= (PP_RING_SLOTS as u64);
        self.active_send[slot] = Some(cur);
        self.send_gen = cur.wrapping_add(1);
        (slot, wait_prev)
    }

    #[allow(dead_code)]
    pub(super) fn complete_recv_slot(&mut self, slot: usize) {
        self.active_recv[slot & 1] = None;
    }

    #[allow(dead_code)]
    pub(super) fn complete_send_slot(&mut self, slot: usize) {
        self.active_send[slot & 1] = None;
    }

    #[allow(dead_code)]
    #[inline]
    pub(super) fn active_recv_slots(&self) -> [Option<u64>; PP_RING_SLOTS] {
        self.active_recv
    }

    #[allow(dead_code)]
    #[inline]
    pub(super) fn active_send_slots(&self) -> [Option<u64>; PP_RING_SLOTS] {
        self.active_send
    }
}

/// Initializes dedicated per-link 2-rank IB NCCL communicators `(pp_recv_comm, pp_send_comm)`
/// in deadlock-free even-links-first / odd-links-second order and warms each link exclusively on
/// its dedicated stream (`pp_recv_stream` vs `pp_send_stream`) so NCCL never serializes send+recv!
pub(super) fn create_pp_link_comms(
    sess: &Session,
    pp_stage: usize,
    pp_size: usize,
    link_uids: &[[u8; ONECAT_NCCL_ID_BYTES]],
    pp_recv_stream: OnecatStream,
    pp_send_stream: OnecatStream,
) -> Result<(Option<Comm>, Option<Comm>)> {
    // `pp_size == 1` (one stage that is first and last, e.g. a DSpark5 TP4 node) has no links.
    if pp_size == 0 || link_uids.len() != pp_size - 1 {
        bail!(
            "create_pp_link_comms: expected {} link UIDs for pp_size={pp_size}, got {}",
            pp_size.saturating_sub(1),
            link_uids.len()
        );
    }
    let has_recv = pp_stage > 0;
    let has_send = pp_stage + 1 < pp_size;
    let mut recv_comm: Option<Comm> = None;
    let mut send_comm: Option<Comm> = None;

    // Parity 0 (even links: 0<->1, 2<->3, ...) then parity 1 (odd links: 1<->2, 3<->4, ...).
    // Every stage touches at most one link per parity round -> 100% deadlock-free init + warmup!
    for parity in 0..2usize {
        if has_send && (pp_stage % 2 == parity) {
            let comm = Comm::new(sess, 0, 2, 0, 1, Some(&link_uids[pp_stage]), None).with_context(
                || {
                    format!(
                        "failed creating PP send IB link {}->{}",
                        pp_stage,
                        pp_stage + 1
                    )
                },
            )?;
            comm.barrier(pp_send_stream)?;
            stream_sync(pp_send_stream)?;
            send_comm = Some(comm);
        }
        if has_recv && ((pp_stage - 1) % 2 == parity) {
            let link_idx = pp_stage - 1;
            let comm = Comm::new(sess, 1, 2, 0, 1, Some(&link_uids[link_idx]), None).with_context(
                || format!("failed creating PP recv IB link {}->{}", link_idx, pp_stage),
            )?;
            comm.barrier(pp_recv_stream)?;
            stream_sync(pp_recv_stream)?;
            recv_comm = Some(comm);
        }
    }

    Ok((recv_comm, send_comm))
}

#[derive(Default)]
struct IbRecvSyncState {
    posted_seq: u64,
    slot_consumed_seq: [u64; PP_RING_SLOTS],
    full_buf_free_seq: u64,
    aborted: Option<String>,
}

/// Cross-thread CUDA event & ordering bridge between Rank 0's dedicated non-blocking IB Receiver
/// Thread (`pp_recv_stream`) and Rank 0's compute worker thread (`compute_stream`).
pub(super) struct PpIbRecvShared {
    ev_recv_done: [Mutex<Event>; PP_RING_SLOTS],
    ev_recv_consumed: [Mutex<Event>; PP_RING_SLOTS],
    sync: Mutex<IbRecvSyncState>,
    cv: Condvar,
}

impl PpIbRecvShared {
    pub(super) fn new(sess: &Session) -> Result<Self> {
        Ok(Self {
            ev_recv_done: [
                Mutex::new(Event::new(sess, false)?),
                Mutex::new(Event::new(sess, false)?),
            ],
            ev_recv_consumed: [
                Mutex::new(Event::new(sess, false)?),
                Mutex::new(Event::new(sess, false)?),
            ],
            sync: Mutex::new(IbRecvSyncState::default()),
            cv: Condvar::new(),
        })
    }

    pub(super) fn abort(&self, msg: &str) {
        if let Ok(mut st) = self.sync.lock() {
            if st.aborted.is_none() {
                st.aborted = Some(msg.to_string());
            }
            self.cv.notify_all();
        }
    }

    /// Signals that `compute_stream` drained all prior reads of full `d_pp_recv`, permitting a
    /// large non-async prefill `ncclRecv` for `step_seq` to write directly into `d_pp_recv`.
    pub(super) fn mark_full_buf_free(&self, step_seq: u64) {
        if let Ok(mut st) = self.sync.lock() {
            if step_seq + 1 > st.full_buf_free_seq {
                st.full_buf_free_seq = step_seq + 1;
            }
            self.cv.notify_all();
        }
    }

    /// Waits until the IB Receiver Thread has posted `ncclRecv` + recorded `ev_recv_done`
    /// for `step_seq` (returns immediately in ~0.1 us when pre-posted ahead of compute!).
    pub(super) fn wait_recv_posted(&self, step_seq: u64) -> Result<()> {
        let mut st = self
            .sync
            .lock()
            .map_err(|_| anyhow::anyhow!("PpIbRecvShared mutex poisoned"))?;
        while st.posted_seq <= step_seq {
            if let Some(ref msg) = st.aborted {
                bail!("PP IB receiver aborted: {msg}");
            }
            st = self
                .cv
                .wait(st)
                .map_err(|_| anyhow::anyhow!("PpIbRecvShared condvar poisoned"))?;
        }
        if let Some(ref msg) = st.aborted {
            bail!("PP IB receiver aborted: {msg}");
        }
        Ok(())
    }

    /// Enqueues a hardware GPU wait on `compute_stream` for `ev_recv_done[slot]` (zero CPU sync).
    pub(super) fn wait_recv_event_on_compute(
        &self,
        slot: usize,
        compute_stream: OnecatStream,
    ) -> Result<()> {
        let ev = self.ev_recv_done[slot & 1]
            .lock()
            .map_err(|_| anyhow::anyhow!("ev_recv_done mutex poisoned"))?;
        stream_wait_event(compute_stream, &ev)?;
        Ok(())
    }

    /// Records `ev_recv_consumed[slot]` on `compute_stream` right after copying `ring[slot] -> d_pp_recv`,
    /// immediately unblocking `pp_recv_stream` to post `async_gen + 2` into `slot`.
    pub(super) fn record_consumed_on_compute(
        &self,
        slot: usize,
        async_gen: u64,
        compute_stream: OnecatStream,
    ) -> Result<()> {
        {
            let ev = self.ev_recv_consumed[slot & 1]
                .lock()
                .map_err(|_| anyhow::anyhow!("ev_recv_consumed mutex poisoned"))?;
            ev.record(compute_stream)?;
        }
        let mut st = self
            .sync
            .lock()
            .map_err(|_| anyhow::anyhow!("PpIbRecvShared mutex poisoned"))?;
        st.slot_consumed_seq[slot & 1] = async_gen + 1;
        self.cv.notify_all();
        Ok(())
    }

    fn wait_slot_consumable(
        &self,
        slot: usize,
        async_gen: u64,
        pp_recv_stream: OnecatStream,
    ) -> Result<()> {
        if async_gen < (PP_RING_SLOTS as u64) {
            return Ok(());
        }
        let need_consumed = async_gen - (PP_RING_SLOTS as u64) + 1;
        {
            let mut st = self
                .sync
                .lock()
                .map_err(|_| anyhow::anyhow!("PpIbRecvShared mutex poisoned"))?;
            while st.slot_consumed_seq[slot & 1] < need_consumed {
                if let Some(ref msg) = st.aborted {
                    bail!("PP IB receiver aborted while waiting for slot {slot}: {msg}");
                }
                st = self
                    .cv
                    .wait(st)
                    .map_err(|_| anyhow::anyhow!("PpIbRecvShared condvar poisoned"))?;
            }
        }
        let ev = self.ev_recv_consumed[slot & 1]
            .lock()
            .map_err(|_| anyhow::anyhow!("ev_recv_consumed mutex poisoned"))?;
        stream_wait_event(pp_recv_stream, &ev)?;
        Ok(())
    }

    fn wait_full_buf_free(&self, step_seq: u64) -> Result<()> {
        let mut st = self
            .sync
            .lock()
            .map_err(|_| anyhow::anyhow!("PpIbRecvShared mutex poisoned"))?;
        while st.full_buf_free_seq <= step_seq {
            if let Some(ref msg) = st.aborted {
                bail!("PP IB receiver aborted waiting for full buf: {msg}");
            }
            st = self
                .cv
                .wait(st)
                .map_err(|_| anyhow::anyhow!("PpIbRecvShared condvar poisoned"))?;
        }
        Ok(())
    }

    fn mark_posted(&self, step_seq: u64) {
        if let Ok(mut st) = self.sync.lock() {
            st.posted_seq = step_seq + 1;
            self.cv.notify_all();
        }
    }
}

enum IbRecvCmd {
    Post {
        step_seq: u64,
        nbytes: usize,
        async_gen: Option<u64>,
    },
    Shutdown,
}

/// Non-blocking Rank-0 IB Receiver Thread on Stages `1..PP-1`: immediately posts `ncclRecv` for
/// incoming micro-batch `m+1` on `pp_recv_stream` into double-buffered `d_pp_recv_ring[(m+1)&1]`
/// while GPUs compute micro-batch `m` and `pp_send_stream` sends micro-batch `m-1`.
pub(super) struct PpIbRecvWorker {
    tx: std_mpsc::Sender<IbRecvCmd>,
    shared: Arc<PpIbRecvShared>,
    handle: Option<JoinHandle<()>>,
}

impl PpIbRecvWorker {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn spawn(
        pp_stage: usize,
        bind_sess: Option<Session>,
        pp_recv_comm: Comm,
        pp_recv_stream: Stream,
        ring_ptrs: [DeviceMutPtr; PP_RING_SLOTS],
        full_ptr: DeviceMutPtr,
        async_slot_bytes: usize,
        recv_peer: i32,
        shared: Arc<PpIbRecvShared>,
    ) -> Result<Self> {
        let (tx, rx) = std_mpsc::channel::<IbRecvCmd>();
        let shared_c = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name(format!("onecat-pp{pp_stage}-ib-recv"))
            .spawn(move || {
                ib_recv_worker_main(
                    bind_sess,
                    pp_recv_comm,
                    pp_recv_stream,
                    ring_ptrs,
                    full_ptr,
                    async_slot_bytes,
                    recv_peer,
                    shared_c,
                    rx,
                );
            })
            .with_context(|| format!("failed spawning PP stage {pp_stage} IB recv worker"))?;
        Ok(Self {
            tx,
            shared,
            handle: Some(handle),
        })
    }

    pub(super) fn post_recv(
        &self,
        step_seq: u64,
        nbytes: usize,
        async_gen: Option<u64>,
    ) -> Result<()> {
        self.tx
            .send(IbRecvCmd::Post {
                step_seq,
                nbytes,
                async_gen,
            })
            .map_err(|_| anyhow::anyhow!("PP IB receiver thread disconnected"))
    }

    pub(super) fn shutdown(&mut self) {
        self.shared.abort("shutdown");
        let _ = self.tx.send(IbRecvCmd::Shutdown);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for PpIbRecvWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[allow(clippy::too_many_arguments)]
fn ib_recv_worker_main(
    bind_sess: Option<Session>,
    pp_recv_comm: Comm,
    pp_recv_stream: Stream,
    ring_ptrs: [DeviceMutPtr; PP_RING_SLOTS],
    full_ptr: DeviceMutPtr,
    async_slot_bytes: usize,
    recv_peer: i32,
    shared: Arc<PpIbRecvShared>,
    rx: std_mpsc::Receiver<IbRecvCmd>,
) {
    if let Some(ref s) = bind_sess
        && let Err(e) = s.bind_thread()
    {
        shared.abort(&format!("IB recv thread device bind failed: {e}"));
        return;
    }
    let raw_stream = pp_recv_stream.raw();
    while let Ok(cmd) = rx.recv() {
        match cmd {
            IbRecvCmd::Shutdown => break,
            IbRecvCmd::Post {
                step_seq,
                nbytes,
                async_gen,
            } => {
                let res = (|| -> Result<()> {
                    if nbytes == 0 {
                        return Ok(());
                    }
                    if let Some(agen) = async_gen {
                        if nbytes > async_slot_bytes {
                            bail!(
                                "PP IB async recv nbytes {nbytes} exceeds ring slot capacity {async_slot_bytes}"
                            );
                        }
                        let slot = (agen as usize) & 1;
                        shared.wait_slot_consumable(slot, agen, raw_stream)?;
                        ops_comm::recv(
                            &pp_recv_comm,
                            ring_ptrs[slot],
                            nbytes,
                            recv_peer,
                            raw_stream,
                        )?;
                        let ev = shared.ev_recv_done[slot]
                            .lock()
                            .map_err(|_| anyhow::anyhow!("ev_recv_done mutex poisoned"))?;
                        ev.record(raw_stream)?;
                    } else {
                        shared.wait_full_buf_free(step_seq)?;
                        ops_comm::recv(&pp_recv_comm, full_ptr, nbytes, recv_peer, raw_stream)?;
                        stream_sync(raw_stream)?;
                    }
                    Ok(())
                })();
                match res {
                    Ok(()) => shared.mark_posted(step_seq),
                    Err(e) => {
                        shared.abort(&e.to_string());
                        break;
                    }
                }
            }
        }
    }
    let _ = stream_sync(raw_stream);
}
