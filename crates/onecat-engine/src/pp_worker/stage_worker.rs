// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Local TP4 PP Stage Worker Pool, Dedicated IB Streams & Async Recv Queue.

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Barrier, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use onecat_models::deepseek_v41::{
    DSPARK_VERIFY_K, DsparkDraftTicket, PP_RING_SLOTS, PdStageKvView,
};
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, Event, ONECAT_NCCL_ID_BYTES, PinnedBuf, Session, Stream,
    stream_sync,
};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{LoadTimings, WeightArena};
use tracing::info;

use crate::request::TokenLogprobInfo;

use super::adaptive_verify::resolve_step_graph_and_xfer;
use super::ib_ring::{PpIbRecvShared, PpIbRecvWorker, PpRingSlotTracker, create_pp_link_comms};
use super::pd_xfer::PdStageXferPool;
use super::radix_sync::StageRadixReplica;
use super::stage_step::execute_pp_rank_step;
use super::stage_worker_init::{locate_dspark_dir, stage_rank_init};
use super::wire::{PpWireFrame, StageReadyReport, StageStepReply};

pub(super) type RecvRingInfo = ([DeviceMutPtr; PP_RING_SLOTS], DeviceMutPtr, usize, usize);

enum StageRankCmd {
    Step {
        step_seq: u64,
        async_recv_gen: Option<u64>,
        frame: Arc<PpWireFrame>,
    },
    Shutdown,
}

pub(super) struct StageRankInit {
    pub(super) rank: usize,
    pub(super) timings: LoadTimings,
    pub(super) graph_s: f64,
    pub(super) captured_buckets: Vec<usize>,
    pub(super) captured_verify_buckets: Vec<usize>,
    pub(super) captured_verify_shapes: Vec<(usize, usize)>,
    pub(super) has_dspark: bool,
    pub(super) has_vision_tower: bool,
    pub(super) usable_kv_blocks: usize,
    pub(super) usable_gdn_slots: usize,
    pub(super) num_prefix_slots: usize,
    pub(super) graph_max_kv_len: i32,
    pub(super) recv_ring_info: Option<RecvRingInfo>,
    pub(super) pd_kv_view: Option<PdStageKvView>,
}

pub(super) struct PinnedI32Buf {
    buf: PinnedBuf<i32>,
    pub(super) len: usize,
}

impl PinnedI32Buf {
    pub(super) fn new_zeroed(len: usize) -> Result<Self> {
        let len = len.max(1);
        let buf = PinnedBuf::zeroed(len)?;
        Ok(Self { buf, len })
    }

    #[inline]
    #[allow(dead_code)]
    pub(super) fn as_slice(&self) -> &[i32] {
        self.buf.as_slice()
    }

    #[inline]
    pub(super) fn as_mut_slice(&mut self) -> &mut [i32] {
        self.buf.as_mut_slice()
    }
}

pub(super) struct StageSamplerBufs {
    pub(super) d_out_tokens: DeviceBuffer,
    pub(super) h_out_tokens: PinnedI32Buf,
}

/// Per-rank CUDA event & double-buffered `[2]` ring handoff state:
/// - `pp_recv_stream` (owned by `PpIbRecvWorker`) overlaps IB recv of micro-batch `m+1`
/// - `compute_stream` computes micro-batch `m`
/// - `pp_send_stream` (owned by Rank 0) overlaps IB send of micro-batch `m-1`
/// - Stage 3 overlaps `ctx_commit` on `compute_stream` with `copy_stream` verify-token D2H!
pub(super) struct StageAsyncState {
    pub(super) ev_prep_done: Event,
    pub(super) ev_verify_done: Event,
    pub(super) ev_vtoks_ready: Event,
    pub(super) ev_compute_done: [Event; PP_RING_SLOTS],
    pub(super) ev_send_done: [Event; PP_RING_SLOTS],
    pub(super) ring_tracker: PpRingSlotTracker,
    pub(super) prep_pending: bool,
    /// Lockstep replicated KV/MLA RadixCache metadata updated from piggybacked `PrefixControlDelta`.
    pub(super) radix_replica: StageRadixReplica,
}

/// Per-rank execution result sent to `StageReplyCollector`; Stage 3 Rank 0 returns
/// `PendingVerifyDspark` immediately after enqueueing `copy_stream` D2H so Rank 0 can submit the
/// next micro-batch onto `compute_stream` with zero CPU wait while the reply thread syncs D2H.
pub(super) enum StageRankReply {
    Ready(StageStepReply),
    PendingVerifyDspark {
        accepted_counts: Vec<i32>,
        accepted_tokens: Vec<i32>,
        logprobs: Vec<Option<TokenLogprobInfo>>,
        ticket: DsparkDraftTicket,
    },
    PendingVerifyDsparkGreedy {
        verify_k: usize,
        input_token_ids: Vec<i32>,
        ticket: DsparkDraftTicket,
    },
}

/// Collects per-step replies across all local TP ranks in strict submission order.
/// On Stages `1..PP-1`, moved to a dedicated reply thread so the TCP reader NEVER stalls on GPUs!
pub(super) struct StageReplyCollector {
    done_rxs: Vec<std_mpsc::Receiver<Result<StageRankReply>>>,
}

impl StageReplyCollector {
    pub(super) fn collect_next(&self) -> Result<StageStepReply> {
        let mut rank0_reply: Option<StageRankReply> = None;
        let mut first_err: Option<anyhow::Error> = None;
        for (rank, rx) in self.done_rxs.iter().enumerate() {
            match rx.recv() {
                Ok(Ok(rep)) => {
                    if rank == 0 {
                        rank0_reply = Some(rep);
                    }
                }
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(anyhow::anyhow!("PP stage rank {rank} channel closed"));
                    }
                }
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        match rank0_reply {
            Some(StageRankReply::Ready(reply)) => Ok(reply),
            Some(StageRankReply::PendingVerifyDspark {
                accepted_counts,
                accepted_tokens,
                logprobs,
                ticket,
            }) => {
                let new_drafts = ticket.finish()?;
                Ok(StageStepReply::Verify6Dspark {
                    accepted_counts,
                    accepted_tokens,
                    new_drafts,
                    logprobs,
                })
            }
            Some(StageRankReply::PendingVerifyDsparkGreedy {
                verify_k,
                input_token_ids,
                ticket,
            }) => {
                let (vtoks, new_drafts) = ticket.finish_with_vtoks()?;
                let vk = verify_k.clamp(1, DSPARK_VERIFY_K);
                let b = vtoks.len() / vk;
                let mut accepted_counts = Vec::with_capacity(b);
                let mut accepted_tokens = Vec::with_capacity(vtoks.len());
                for s in 0..b {
                    let base = s * vk;
                    let mut acc = 1usize;
                    while acc < vk && vtoks[base + acc - 1] == input_token_ids[base + acc] {
                        acc += 1;
                    }
                    accepted_counts.push(acc as i32);
                    accepted_tokens.extend_from_slice(&vtoks[base..base + acc]);
                }
                Ok(StageStepReply::Verify6Dspark {
                    accepted_counts,
                    accepted_tokens,
                    new_drafts,
                    logprobs: Vec::new(),
                })
            }
            None => Ok(StageStepReply::Empty),
        }
    }
}

pub(super) struct LocalPpStagePool {
    txs: Vec<std_mpsc::Sender<StageRankCmd>>,
    collector: Option<StageReplyCollector>,
    ib_recv_worker: Option<PpIbRecvWorker>,
    ib_recv_shared: Option<Arc<PpIbRecvShared>>,
    pd_xfer_pool: Option<Arc<PdStageXferPool>>,
    recv_bytes_per_tok: usize,
    recv_async_slot_bytes: usize,
    next_step_seq: u64,
    next_async_recv_gen: u64,
    threads: Vec<JoinHandle<()>>,
    pub(super) has_vision_tower: bool,
    pub(super) report: StageReadyReport,
}

impl LocalPpStagePool {
    pub(super) fn start(
        config: &EngineConfig,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        link_uids: &[[u8; ONECAT_NCCL_ID_BYTES]],
        t_boot: Instant,
    ) -> Result<Self> {
        if !model_cfg.family.supports_pipeline_parallel() {
            bail!(
                "multi-node PP worker is not supported for model family {:?}",
                model_cfg.family
            );
        }

        let devices = plan.devices.clone();
        let world_size = devices.len();
        WeightArena::validate_pack(
            &config.pack_dir,
            world_size,
            config.pp_size,
            config.pp_stage,
        )?;
        // All TP ranks must agree on the same sidecar before entering collectives.
        let dspark_dir = if config.mtp_steps > 0 && config.pp_stage + 1 == config.pp_size {
            locate_dspark_dir(&config.pack_dir)
        } else {
            None
        };
        if let Some(dir) = &dspark_dir {
            WeightArena::validate_pack(dir, world_size, 1, 0)?;
        }
        let mut sessions = Vec::with_capacity(world_size);
        for &dev_id in &devices {
            sessions.push(Session::new(dev_id)?);
        }
        let mut tp_comms: Vec<Option<Comm>> = if world_size > 1 {
            Comm::create_local_p2p(&sessions)?
                .into_iter()
                .map(Some)
                .collect()
        } else {
            vec![None]
        };

        // Rank 0 initializes dedicated per-link 2-rank IB NCCL communicators on dedicated
        // high-priority `pp_recv_stream` and `pp_send_stream` (100% full-duplex IB overlap!).
        let dev0 = sessions[0].device_id();
        info!(
            pp_stage = config.pp_stage,
            pp_size = config.pp_size,
            dev = dev0,
            "initializing rank-0 full-duplex IB NCCL PP link communicators"
        );
        let pp_recv_stream = Stream::new(&sessions[0], true)?;
        let pp_send_stream = Stream::new(&sessions[0], true)?;
        let (pp_recv_comm, pp_send_comm) = create_pp_link_comms(
            &sessions[0],
            config.pp_stage,
            config.pp_size,
            link_uids,
            pp_recv_stream.raw(),
            pp_send_stream.raw(),
        )?;
        let boot_s = t_boot.elapsed().as_secs_f64();
        info!(
            pp_stage = config.pp_stage,
            boot_s = format!("{boot_s:.3}"),
            has_recv = pp_recv_comm.is_some(),
            has_send = pp_send_comm.is_some(),
            "PP full-duplex IB NCCL link communicators ready"
        );

        let ib_recv_shared = if config.pp_stage > 0 {
            Some(Arc::new(PpIbRecvShared::new(&sessions[0])?))
        } else {
            None
        };

        let mut pp_send_comms: Vec<Option<Comm>> = (0..world_size).map(|_| None).collect();
        let mut pp_send_streams: Vec<Option<Stream>> = (0..world_size).map(|_| None).collect();
        pp_send_comms[0] = pp_send_comm;
        if config.pp_stage + 1 < config.pp_size {
            pp_send_streams[0] = Some(pp_send_stream);
        } else {
            drop(pp_send_stream);
        }

        let tp_barrier = Arc::new(Barrier::new(world_size));
        let graph_abort = Arc::new(AtomicBool::new(false));
        let recv_ok = Arc::new(AtomicBool::new(true));
        let (init_tx, init_rx) = std_mpsc::channel::<Result<StageRankInit>>();
        let mut txs = Vec::with_capacity(world_size);
        let mut done_rxs = Vec::with_capacity(world_size);
        let mut threads = Vec::with_capacity(world_size);

        for rank in 0..world_size {
            let sess = sessions.remove(0);
            let tp_comm = tp_comms.remove(0);
            let send_comm = pp_send_comms.remove(0);
            let send_stream = pp_send_streams.remove(0);
            let recv_shared = ib_recv_shared.clone();
            let (cmd_tx, cmd_rx) = std_mpsc::channel::<StageRankCmd>();
            let (done_tx, done_rx) = std_mpsc::channel::<Result<StageRankReply>>();
            txs.push(cmd_tx);
            done_rxs.push(done_rx);

            let cfg_c = config.clone();
            let dspark_dir = dspark_dir.clone();
            let mcfg_c = model_cfg.clone();
            let plan_c = plan.clone();
            let barrier_c = Arc::clone(&tp_barrier);
            let abort_c = Arc::clone(&graph_abort);
            let recv_ok_c = Arc::clone(&recv_ok);
            let init_tx_c = init_tx.clone();

            let h = thread::Builder::new()
                .name(format!("onecat-pp{}-r{rank}", config.pp_stage))
                .spawn(move || {
                    stage_rank_worker_main(
                        rank,
                        world_size,
                        sess,
                        tp_comm,
                        send_comm,
                        send_stream,
                        recv_shared,
                        cfg_c,
                        dspark_dir,
                        mcfg_c,
                        plan_c,
                        barrier_c,
                        abort_c,
                        recv_ok_c,
                        init_tx_c,
                        cmd_rx,
                        done_tx,
                    );
                })
                .with_context(|| format!("failed to spawn PP stage rank {rank} thread"))?;
            threads.push(h);
        }
        drop(init_tx);

        let mut reports = Vec::with_capacity(world_size);
        for _ in 0..world_size {
            let rep = init_rx
                .recv()
                .context("PP stage rank worker closed unexpectedly during init")??;
            reports.push(rep);
        }
        reports.sort_by_key(|r| r.rank);

        let mut recv_bytes_per_tok = 0usize;
        let mut recv_async_slot_bytes = 0usize;
        let ib_recv_worker = if config.pp_stage > 0 {
            let (ring_ptrs, full_ptr, slot_bytes, bpt) = reports[0]
                .recv_ring_info
                .take()
                .ok_or_else(|| anyhow::anyhow!("rank 0 missing PP recv ring info"))?;
            let recv_comm = pp_recv_comm.ok_or_else(|| {
                anyhow::anyhow!("PP stage {} missing pp_recv_comm", config.pp_stage)
            })?;
            let shared = ib_recv_shared.as_ref().ok_or_else(|| {
                anyhow::anyhow!("PP stage {} missing ib_recv_shared", config.pp_stage)
            })?;
            let bind_sess = if dev0 != 0 {
                Some(Session::new(dev0)?)
            } else {
                None
            };
            recv_bytes_per_tok = bpt;
            recv_async_slot_bytes = slot_bytes;
            Some(PpIbRecvWorker::spawn(
                config.pp_stage,
                bind_sess,
                recv_comm,
                pp_recv_stream,
                ring_ptrs,
                full_ptr,
                slot_bytes,
                0,
                Arc::clone(shared),
            )?)
        } else {
            drop(pp_recv_comm);
            drop(pp_recv_stream);
            None
        };

        let pread_h2d_s = reports
            .iter()
            .map(|r| r.timings.pread_h2d_s)
            .fold(0.0_f64, f64::max);
        let broadcast_s = reports
            .iter()
            .map(|r| r.timings.broadcast_s)
            .fold(0.0_f64, f64::max);
        let repack_s = reports
            .iter()
            .map(|r| r.timings.repack_s)
            .fold(0.0_f64, f64::max);
        let graph_s = reports.iter().map(|r| r.graph_s).fold(0.0_f64, f64::max);
        let total_file_bytes: u64 = reports.iter().map(|r| r.timings.file_bytes_read).sum();
        let usable_kv_blocks = reports
            .iter()
            .map(|r| r.usable_kv_blocks)
            .min()
            .unwrap_or(16);
        let usable_gdn_slots = reports
            .iter()
            .map(|r| r.usable_gdn_slots)
            .min()
            .unwrap_or(plan.max_concurrency);
        let num_prefix_slots = reports
            .iter()
            .map(|r| r.num_prefix_slots)
            .min()
            .unwrap_or(0);
        let graph_max_kv_len = reports
            .iter()
            .map(|r| r.graph_max_kv_len)
            .min()
            .unwrap_or(16384);
        let captured_buckets = reports[0].captured_buckets.clone();
        let captured_verify_buckets = reports[0].captured_verify_buckets.clone();
        let captured_verify_shapes = reports[0].captured_verify_shapes.clone();
        let has_dspark = reports.iter().all(|r| r.has_dspark);
        let has_vision_tower = reports.iter().all(|r| r.has_vision_tower);

        let pd_xfer_pool = if plan.scheduler.pd_role.is_disaggregated() {
            let mut kv_views = Vec::with_capacity(world_size);
            for r in &mut reports {
                let view = r.pd_kv_view.take().ok_or_else(|| {
                    anyhow::anyhow!(
                        "PP stage {} rank {} missing PdStageKvView",
                        config.pp_stage,
                        r.rank
                    )
                })?;
                kv_views.push(view);
            }
            Some(PdStageXferPool::spawn(config.pp_stage, &devices, kv_views)?)
        } else {
            None
        };

        Ok(Self {
            txs,
            collector: Some(StageReplyCollector { done_rxs }),
            ib_recv_worker,
            ib_recv_shared,
            pd_xfer_pool,
            recv_bytes_per_tok,
            recv_async_slot_bytes,
            next_step_seq: 0,
            next_async_recv_gen: 0,
            threads,
            has_vision_tower,
            report: StageReadyReport {
                usable_kv_blocks,
                usable_gdn_slots,
                num_prefix_slots,
                graph_max_kv_len,
                captured_buckets,
                captured_verify_buckets,
                captured_verify_shapes,
                has_dspark,
                boot_s,
                pread_h2d_s,
                broadcast_s,
                repack_s,
                graph_s,
                total_file_bytes,
            },
        })
    }

    pub(super) fn take_reply_collector(&mut self) -> Result<StageReplyCollector> {
        self.collector
            .take()
            .ok_or_else(|| anyhow::anyhow!("LocalPpStagePool reply collector already taken"))
    }

    pub(super) fn ib_recv_shared(&self) -> Option<Arc<PpIbRecvShared>> {
        self.ib_recv_shared.clone()
    }

    pub(super) fn pd_xfer_pool(&self) -> Option<Arc<PdStageXferPool>> {
        self.pd_xfer_pool.clone()
    }

    pub(super) fn abort_ib_recv(&self, msg: &str) {
        if let Some(ref shared) = self.ib_recv_shared {
            shared.abort(msg);
        }
    }

    /// Non-blocking submission: immediately posts upstream IB `ncclRecv` onto `PpIbRecvWorker`
    /// (Stages `1..PP-1`) and enqueues the step across all local TP rank threads without blocking.
    pub(super) fn submit_local_step(&mut self, frame: Arc<PpWireFrame>) -> Result<u32> {
        let mb_id = frame.micro_batch_id;
        let step_seq = self.next_step_seq;
        self.next_step_seq = self.next_step_seq.wrapping_add(1);
        let async_recv_gen = if let Some(ref recv_w) = self.ib_recv_worker {
            let (_, xfer_tokens, is_async) = resolve_step_graph_and_xfer(
                &frame,
                |b| self.report.captured_buckets.contains(&b),
                |vb, vk| self.report.captured_verify_shapes.contains(&(vb, vk)),
            );
            let nbytes = (xfer_tokens.max(0) as usize) * self.recv_bytes_per_tok;
            let use_async = is_async && nbytes > 0 && nbytes <= self.recv_async_slot_bytes;
            let agen = if use_async {
                let g = self.next_async_recv_gen;
                self.next_async_recv_gen = self.next_async_recv_gen.wrapping_add(1);
                Some(g)
            } else {
                None
            };
            recv_w.post_recv(step_seq, nbytes, agen)?;
            agen
        } else {
            None
        };
        for tx in &self.txs {
            tx.send(StageRankCmd::Step {
                step_seq,
                async_recv_gen,
                frame: Arc::clone(&frame),
            })
            .map_err(|_| anyhow::anyhow!("PP stage rank thread disconnected"))?;
        }
        Ok(mb_id)
    }

    pub(super) fn execute_local_step(&mut self, frame: Arc<PpWireFrame>) -> Result<StageStepReply> {
        let _ = self.submit_local_step(frame)?;
        self.collector
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("LocalPpStagePool reply collector already taken"))?
            .collect_next()
    }

    pub(super) fn shutdown(&mut self) {
        // Strict drop order: stop & join PD xfer threads + IB receiver thread FIRST while
        // Rank 0..TP-1 VRAM buffers are still alive, then stop all TP rank worker threads!
        if let Some(pd_pool) = self.pd_xfer_pool.take() {
            pd_pool.shutdown();
        }
        if let Some(mut recv_w) = self.ib_recv_worker.take() {
            recv_w.shutdown();
        }
        for tx in &self.txs {
            let _ = tx.send(StageRankCmd::Shutdown);
        }
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for LocalPpStagePool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[allow(clippy::too_many_arguments)]
fn stage_rank_worker_main(
    rank: usize,
    world_size: usize,
    sess: Session,
    tp_comm: Option<Comm>,
    pp_send_comm: Option<Comm>,
    pp_send_stream: Option<Stream>,
    ib_recv_shared: Option<Arc<PpIbRecvShared>>,
    config: EngineConfig,
    dspark_dir: Option<std::path::PathBuf>,
    model_cfg: ModelConfig,
    plan: SM70ExecutionPlan,
    tp_barrier: Arc<Barrier>,
    graph_abort: Arc<AtomicBool>,
    recv_ok: Arc<AtomicBool>,
    init_tx: std_mpsc::Sender<Result<StageRankInit>>,
    cmd_rx: std_mpsc::Receiver<StageRankCmd>,
    done_tx: std_mpsc::Sender<Result<StageRankReply>>,
) {
    let init_res = stage_rank_init(
        rank,
        world_size,
        &sess,
        tp_comm.as_ref(),
        pp_send_comm,
        &config,
        dspark_dir.as_deref(),
        &model_cfg,
        &plan,
        &tp_barrier,
        &graph_abort,
    );
    let (mut runner, graph_cache, mut sampler_bufs, report) = match init_res {
        Ok(ok) => ok,
        Err(e) => {
            if let Some(ref shared) = ib_recv_shared {
                shared.abort(&e.to_string());
            }
            let _ = init_tx.send(Err(e));
            return;
        }
    };
    let mut async_state = match (|| -> Result<StageAsyncState> {
        Ok(StageAsyncState {
            ev_prep_done: Event::new(&sess, false)?,
            ev_verify_done: Event::new(&sess, false)?,
            ev_vtoks_ready: Event::new(&sess, false)?,
            ev_compute_done: [Event::new(&sess, false)?, Event::new(&sess, false)?],
            ev_send_done: [Event::new(&sess, false)?, Event::new(&sess, false)?],
            ring_tracker: PpRingSlotTracker::default(),
            prep_pending: false,
            radix_replica: StageRadixReplica::default(),
        })
    })() {
        Ok(st) => st,
        Err(e) => {
            if let Some(ref shared) = ib_recv_shared {
                shared.abort(&e.to_string());
            }
            let _ = init_tx.send(Err(e));
            return;
        }
    };
    if init_tx.send(Ok(report)).is_err() {
        return;
    }

    let stream = sess.compute_stream();
    let raw_send_stream = pp_send_stream.as_ref().map(Stream::raw);
    let vocab_size = model_cfg.vocab_size as i32;
    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            StageRankCmd::Shutdown => break,
            StageRankCmd::Step {
                step_seq,
                async_recv_gen,
                frame,
            } => {
                let res = execute_pp_rank_step(
                    rank,
                    world_size,
                    &sess,
                    tp_comm.as_ref(),
                    &mut runner,
                    &graph_cache,
                    &mut sampler_bufs,
                    &mut async_state,
                    &tp_barrier,
                    &recv_ok,
                    step_seq,
                    async_recv_gen,
                    ib_recv_shared.as_deref(),
                    &frame,
                    vocab_size,
                    stream,
                    raw_send_stream,
                );
                if done_tx.send(res).is_err() {
                    break;
                }
            }
        }
    }
    let _ = stream_sync(stream);
    if let Some(s) = raw_send_stream {
        let _ = stream_sync(s);
    }
    drop(pp_send_stream);
}
