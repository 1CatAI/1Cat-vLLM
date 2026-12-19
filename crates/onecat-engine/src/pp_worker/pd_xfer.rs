// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Dedicated Per-Stage IB RDMA/NCCL KV & Slot State Transfer Pool.
//
// Owns 1 OS thread + 1 dedicated `pd_xfer_stream` + 24 MiB staging buffer per local TP/DCP rank
// so cross-cluster Prefill -> Decode KV transfers execute concurrently on 16 parallel GPU-to-GPU
// InfiniBand lanes (`P[stage s, rank r] -> D[stage s, rank r]`) with ZERO contention against
// `compute_stream` CUDA-Graph Decode and ZERO `unsafe` blocks.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use onecat_models::deepseek_v41::PdStageKvView;
use onecat_ops::comm as ops_comm;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, ONECAT_NCCL_ID_BYTES, PinnedBuf, Session, Stream,
    stream_sync,
};
use tracing::info;

/// Contiguous GPU staging buffer per rank (24 MiB fits ~2,200 physical KV blocks = ~140K tokens
/// in a single chunk and easily fits per-slot window rings + C2 + DSpark context rings).
const PD_STAGE_BUF_BYTES: usize = 24 * 1024 * 1024;
/// Maximum physical block IDs uploaded per gather/scatter chunk.
const PD_MAX_CHUNK_BLOCKS: usize = 4096;

/// Aggregate transfer stats for one stage (summed across all local TP/DCP ranks).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PdStageTransferStats {
    pub(crate) bytes: u64,
    pub(crate) elapsed_us: u64,
}

enum PdRankCmd {
    Connect {
        peer_id: u64,
        is_prefill: bool,
        uid: [u8; ONECAT_NCCL_ID_BYTES],
        reply: std_mpsc::Sender<Result<()>>,
    },
    Disconnect {
        peer_id: u64,
        reply: std_mpsc::Sender<Result<()>>,
    },
    Transfer {
        peer_id: u64,
        is_send: bool,
        state_slot: i32,
        include_dspark: bool,
        vblocks: Arc<[i32]>,
        reply: std_mpsc::Sender<Result<u64>>,
    },
    Shutdown,
}

/// Dedicated per-stage multi-rank IB transfer worker pool (strictly shut down BEFORE
/// `LocalPpStagePool` drops `DeepseekV41Rank` VRAM allocations).
pub(crate) struct PdStageXferPool {
    pp_stage: usize,
    tp_size: usize,
    txs: Mutex<Vec<std_mpsc::Sender<PdRankCmd>>>,
    threads: Mutex<Vec<JoinHandle<()>>>,
}

impl PdStageXferPool {
    pub(crate) fn spawn(
        pp_stage: usize,
        devices: &[i32],
        kv_views: Vec<PdStageKvView>,
    ) -> Result<Arc<Self>> {
        let tp_size = devices.len();
        if kv_views.len() != tp_size {
            bail!(
                "PdStageXferPool expected {tp_size} kv_views for stage {pp_stage}, got {}",
                kv_views.len()
            );
        }
        let mut txs = Vec::with_capacity(tp_size);
        let mut threads = Vec::with_capacity(tp_size);
        let (init_tx, init_rx) = std_mpsc::channel::<Result<usize>>();

        for (rank, (&dev_id, kv_view)) in devices.iter().zip(kv_views).enumerate() {
            let (cmd_tx, cmd_rx) = std_mpsc::channel::<PdRankCmd>();
            let init_tx_c = init_tx.clone();
            let h = thread::Builder::new()
                .name(format!("onecat-pd-s{pp_stage}-r{rank}"))
                .spawn(move || {
                    pd_rank_worker_main(pp_stage, rank, dev_id, kv_view, init_tx_c, cmd_rx);
                })
                .with_context(|| {
                    format!("failed spawning PD xfer worker stage {pp_stage} rank {rank}")
                })?;
            txs.push(cmd_tx);
            threads.push(h);
        }
        drop(init_tx);

        for _ in 0..tp_size {
            let _ = init_rx
                .recv()
                .context("PD xfer worker exited prematurely during init")??;
        }
        info!(
            pp_stage,
            tp_size,
            stage_buf_mib = PD_STAGE_BUF_BYTES / (1024 * 1024),
            "PD stage IB transfer pool ready"
        );
        Ok(Arc::new(Self {
            pp_stage,
            tp_size,
            txs: Mutex::new(txs),
            threads: Mutex::new(threads),
        }))
    }

    #[inline]
    pub(crate) fn tp_size(&self) -> usize {
        self.tp_size
    }

    /// Connects all `tp_size` 2-rank IB NCCL communicators (`rank 0 = Prefill, rank 1 = Decode`)
    /// sequentially `rank 0 -> 1 -> ... -> tp-1` so Prefill and Decode initialize in strict
    /// deadlock-free lockstep with zero intra-process NCCL init lock contention.
    pub(crate) fn connect_peer(
        &self,
        peer_id: u64,
        is_prefill: bool,
        uids: &[[u8; ONECAT_NCCL_ID_BYTES]],
    ) -> Result<()> {
        if uids.len() != self.tp_size {
            bail!(
                "PdStageXferPool::connect_peer stage {}: expected {} UIDs, got {}",
                self.pp_stage,
                self.tp_size,
                uids.len()
            );
        }
        let txs = self
            .txs
            .lock()
            .map_err(|_| anyhow::anyhow!("PdStageXferPool txs mutex poisoned"))?;
        for (rank, (&uid, tx)) in uids.iter().zip(txs.iter()).enumerate() {
            let (rtx, rrx) = std_mpsc::channel();
            tx.send(PdRankCmd::Connect {
                peer_id,
                is_prefill,
                uid,
                reply: rtx,
            })
            .map_err(|_| {
                anyhow::anyhow!(
                    "PD xfer worker stage {} rank {rank} disconnected",
                    self.pp_stage
                )
            })?;
            rrx.recv().with_context(|| {
                format!(
                    "PD xfer worker stage {} rank {rank} dropped connect reply",
                    self.pp_stage
                )
            })??;
        }
        info!(
            pp_stage = self.pp_stage,
            peer_id, is_prefill, "PD stage IB NCCL links connected"
        );
        Ok(())
    }

    /// Disconnects and frees cached 2-rank IB NCCL communicators for `peer_id`.
    pub(crate) fn disconnect_peer(&self, peer_id: u64) -> Result<()> {
        let txs = self
            .txs
            .lock()
            .map_err(|_| anyhow::anyhow!("PdStageXferPool txs mutex poisoned"))?;
        let mut rxs = Vec::with_capacity(txs.len());
        for tx in txs.iter() {
            let (rtx, rrx) = std_mpsc::channel();
            let _ = tx.send(PdRankCmd::Disconnect {
                peer_id,
                reply: rtx,
            });
            rxs.push(rrx);
        }
        for rx in rxs {
            let _ = rx.recv();
        }
        Ok(())
    }

    /// Executes one full KV-block + per-slot-state IB transfer across all `tp_size` ranks in parallel.
    pub(crate) fn transfer_kv_and_slot(
        &self,
        peer_id: u64,
        is_send: bool,
        state_slot: i32,
        include_dspark: bool,
        vblocks: Vec<i32>,
    ) -> Result<PdStageTransferStats> {
        let t0 = Instant::now();
        let vblocks_arc: Arc<[i32]> = Arc::from(vblocks);
        let txs = self
            .txs
            .lock()
            .map_err(|_| anyhow::anyhow!("PdStageXferPool txs mutex poisoned"))?;
        let mut rxs = Vec::with_capacity(txs.len());
        for (rank, tx) in txs.iter().enumerate() {
            let (rtx, rrx) = std_mpsc::channel();
            tx.send(PdRankCmd::Transfer {
                peer_id,
                is_send,
                state_slot,
                include_dspark,
                vblocks: Arc::clone(&vblocks_arc),
                reply: rtx,
            })
            .map_err(|_| {
                anyhow::anyhow!(
                    "PD xfer worker stage {} rank {rank} disconnected",
                    self.pp_stage
                )
            })?;
            rxs.push((rank, rrx));
        }
        drop(txs);

        let mut total_bytes = 0u64;
        let mut first_err: Option<anyhow::Error> = None;
        for (rank, rx) in rxs {
            match rx.recv() {
                Ok(Ok(bytes)) => total_bytes = total_bytes.saturating_add(bytes),
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(anyhow::anyhow!(
                            "PD xfer worker stage {} rank {rank} dropped transfer reply",
                            self.pp_stage
                        ));
                    }
                }
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(PdStageTransferStats {
            bytes: total_bytes,
            elapsed_us: t0.elapsed().as_micros() as u64,
        })
    }

    /// Gracefully stops and joins all rank transfer threads (must run BEFORE VRAM pools drop).
    pub(crate) fn shutdown(&self) {
        if let Ok(mut txs) = self.txs.lock() {
            for tx in txs.drain(..) {
                let _ = tx.send(PdRankCmd::Shutdown);
            }
        }
        if let Ok(mut threads) = self.threads.lock() {
            for h in threads.drain(..) {
                let _ = h.join();
            }
        }
    }
}

impl Drop for PdStageXferPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn pd_rank_worker_main(
    pp_stage: usize,
    rank: usize,
    dev_id: i32,
    kv_view: PdStageKvView,
    init_tx: std_mpsc::Sender<Result<usize>>,
    cmd_rx: std_mpsc::Receiver<PdRankCmd>,
) {
    let init_res = (|| -> Result<(Session, Stream, DeviceBuffer, DeviceBuffer, PinnedBuf<i32>)> {
        let sess = Session::new(dev_id)?;
        sess.bind_thread()?;
        let xfer_stream = Stream::new(&sess, false)?;
        let stage_buf = sess.alloc_buffer(PD_STAGE_BUF_BYTES)?;
        let d_phys_blocks = sess.alloc_buffer(PD_MAX_CHUNK_BLOCKS * std::mem::size_of::<i32>())?;
        let h_phys_blocks = PinnedBuf::zeroed(PD_MAX_CHUNK_BLOCKS)?;
        Ok((sess, xfer_stream, stage_buf, d_phys_blocks, h_phys_blocks))
    })();
    let (sess, xfer_stream, stage_buf, d_phys_blocks, mut h_phys_blocks) = match init_res {
        Ok(ok) => {
            if init_tx.send(Ok(rank)).is_err() {
                return;
            }
            ok
        }
        Err(e) => {
            let _ = init_tx.send(Err(e));
            return;
        }
    };

    let raw_stream = xfer_stream.raw();
    let mut peers: HashMap<u64, Comm> = HashMap::new();
    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            PdRankCmd::Shutdown => break,
            PdRankCmd::Connect {
                peer_id,
                is_prefill,
                uid,
                reply,
            } => {
                let res = (|| -> Result<()> {
                    let my_rank = if is_prefill { 0 } else { 1 };
                    let comm = Comm::new(&sess, my_rank, 2, 0, 1, Some(&uid), None).with_context(
                        || {
                            format!(
                                "PD NCCL init failed on stage {pp_stage} rank {rank} peer {peer_id}"
                            )
                        },
                    )?;
                    comm.barrier(raw_stream)?;
                    stream_sync(raw_stream)?;
                    peers.insert(peer_id, comm);
                    Ok(())
                })();
                let _ = reply.send(res);
            }
            PdRankCmd::Disconnect { peer_id, reply } => {
                let _ = stream_sync(raw_stream);
                peers.remove(&peer_id);
                let _ = reply.send(Ok(()));
            }
            PdRankCmd::Transfer {
                peer_id,
                is_send,
                state_slot,
                include_dspark,
                vblocks,
                reply,
            } => {
                let res = execute_rank_transfer(
                    &kv_view,
                    peers.get(&peer_id),
                    is_send,
                    state_slot,
                    include_dspark,
                    &vblocks,
                    &stage_buf,
                    &d_phys_blocks,
                    &mut h_phys_blocks,
                    raw_stream,
                );
                let _ = reply.send(res);
            }
        }
    }
    let _ = stream_sync(raw_stream);
    drop(peers);
    drop(xfer_stream);
    drop(sess);
}

#[allow(clippy::too_many_arguments)]
fn execute_rank_transfer(
    kv_view: &PdStageKvView,
    comm: Option<&Comm>,
    is_send: bool,
    state_slot: i32,
    include_dspark: bool,
    vblocks: &[i32],
    stage_buf: &DeviceBuffer,
    d_phys_blocks: &DeviceBuffer,
    h_phys_blocks: &mut PinnedBuf<i32>,
    stream: onecat_ops::OnecatStream,
) -> Result<u64> {
    let comm = comm.ok_or_else(|| {
        anyhow::anyhow!(
            "PD peer communicator not connected on stage {} rank {}",
            kv_view.pp_stage,
            kv_view.rank
        )
    })?;
    let peer_rank = if is_send { 1 } else { 0 };
    let stage_mut = DeviceMutPtr::from_buf(stage_buf);
    let stage_ptr = DevicePtr::from_buf(stage_buf);
    let stage_cap = stage_buf.len();
    let d_pb_ptr = DevicePtr::from_buf(d_phys_blocks);

    let mut total_bytes = 0u64;

    // 1. Transfer DCP-owned compressed INT8 KV + Indexer-K blocks in chunked batches.
    let owned_phys = kv_view.filter_owned_phys_blocks(vblocks);
    let bpb = kv_view.bytes_per_phys_block();
    if !owned_phys.is_empty() && bpb > 0 {
        let max_blocks_per_chunk = (stage_cap / bpb)
            .min(h_phys_blocks.len())
            .clamp(1, PD_MAX_CHUNK_BLOCKS);
        let mut off = 0usize;
        while off < owned_phys.len() {
            if off > 0 {
                stream_sync(stream)?;
            }
            let chunk = (owned_phys.len() - off).min(max_blocks_per_chunk);
            h_phys_blocks[..chunk].copy_from_slice(&owned_phys[off..off + chunk]);
            d_phys_blocks.copy_from_host_slice(&h_phys_blocks[..chunk], stream)?;
            let nbytes = chunk * bpb;
            if is_send {
                let packed = kv_view.transfer_kv_blocks_chunk(
                    d_pb_ptr, chunk, stage_mut, stage_cap, false, stream,
                )?;
                ops_comm::send(comm, stage_ptr, packed, peer_rank, stream)?;
                total_bytes = total_bytes.saturating_add(packed as u64);
            } else {
                ops_comm::recv(comm, stage_mut, nbytes, peer_rank, stream)?;
                let unpacked = kv_view.transfer_kv_blocks_chunk(
                    d_pb_ptr, chunk, stage_mut, stage_cap, true, stream,
                )?;
                total_bytes = total_bytes.saturating_add(unpacked as u64);
            }
            off += chunk;
        }
    }

    // 2. Transfer terminal per-slot states (144-tok Window Rings + C2 partial + Stage-3 DSpark ctx).
    let slot_bytes = kv_view.slot_state_bytes(include_dspark);
    if slot_bytes > 0 {
        if is_send {
            let packed = kv_view.transfer_slot_state(
                state_slot,
                include_dspark,
                stage_mut,
                stage_cap,
                false,
                stream,
            )?;
            ops_comm::send(comm, stage_ptr, packed, peer_rank, stream)?;
            total_bytes = total_bytes.saturating_add(packed as u64);
        } else {
            ops_comm::recv(comm, stage_mut, slot_bytes, peer_rank, stream)?;
            let unpacked = kv_view.transfer_slot_state(
                state_slot,
                include_dspark,
                stage_mut,
                stage_cap,
                true,
                stream,
            )?;
            total_bytes = total_bytes.saturating_add(unpacked as u64);
        }
    }

    stream_sync(stream)?;
    Ok(total_bytes)
}
