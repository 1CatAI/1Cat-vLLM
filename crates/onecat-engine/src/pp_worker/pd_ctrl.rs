// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Dedicated Sideband TCP PD Control Plane (Stage 0 <-> Stages 1..PP-1).
//
// Operates on `pp_master_port + 1` completely decoupled from the hot-path `TAG_STEP`/`TAG_TOKENS`
// pipeline so cross-cluster IB RDMA KV transfers (`PdStageXferPool`) overlap 100% with active
// Decode CUDA-Graph execution on Stages 0..PP-1 with ZERO Decode stall or frame interleaving.

use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use onecat_ops::ONECAT_NCCL_ID_BYTES;
use tracing::{info, warn};

use super::pd_xfer::PdStageXferPool;
use super::wire::{
    WireReader, WireWriter, connect_with_retry, parse_master_port, read_frame, write_frame,
};

const TAG_PD_HELLO: u8 = 20;
const TAG_PD_CONNECT: u8 = 21;
const TAG_PD_TRANSFER: u8 = 22;
const TAG_PD_DISCONNECT: u8 = 23;
const TAG_PD_ACK: u8 = 24;
const TAG_PD_SHUTDOWN: u8 = 25;

/// Aggregate cross-stage IB transfer metrics returned by [`PdClusterTransport::transfer_kv_and_slot`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PdClusterTransferReport {
    pub total_bytes: u64,
    pub elapsed_ms: f64,
}

/// Derives the sideband PD control TCP port (`pp_master_port + 1`).
pub(crate) fn pd_ctrl_port(pp_master: Option<&str>) -> Result<u16> {
    let base = parse_master_port(pp_master)?;
    base.checked_add(1)
        .ok_or_else(|| anyhow::anyhow!("PD control port overflow from --pp-master port {base}"))
}

/// Derives the sideband PD control `host:port` string for non-zero PP worker stages.
pub(crate) fn pd_ctrl_master_addr(pp_master: &str) -> Result<String> {
    let port = pd_ctrl_port(Some(pp_master))?;
    let host = match pp_master.rsplit_once(':') {
        Some((h, _)) => h,
        None => pp_master,
    };
    Ok(format!("{host}:{port}"))
}

/// Stage-0 cluster-wide PD IB RDMA transport coordinator (safe to call concurrently with
/// `pp_coordinator_loop` running nonstop CUDA-Graph Decode!).
pub struct PdClusterTransport {
    stage0_xfer: Arc<PdStageXferPool>,
    peer_ctrl: Mutex<Vec<TcpStream>>, // ordered [stage 1, ..., stage pp_size - 1]
    pp_size: usize,
    tp_size: usize,
    dcp_size: usize,
    block_size: usize,
    has_dspark: bool,
}

impl PdClusterTransport {
    /// Binds Stage 0's sideband PD control listener on `pp_master_port + 1` before workers boot.
    pub(crate) fn bind_listener(pp_master: Option<&str>) -> Result<TcpListener> {
        let port = pd_ctrl_port(pp_master)?;
        let addr = format!("0.0.0.0:{port}");
        let listener = TcpListener::bind(&addr)
            .with_context(|| format!("Stage 0 failed to bind PD sideband TCP socket {addr}"))?;
        info!(bind_addr = %addr, "PD sideband control listener ready");
        Ok(listener)
    }

    /// Accepts sideband connections from Stages `1..pp_size-1` and constructs the cluster transport.
    pub(crate) fn accept_stages(
        listener: TcpListener,
        stage0_xfer: Arc<PdStageXferPool>,
        pp_size: usize,
        tp_size: usize,
        dcp_size: usize,
        block_size: usize,
        has_dspark: bool,
    ) -> Result<Arc<Self>> {
        let mut peers: Vec<Option<TcpStream>> = (0..pp_size).map(|_| None).collect();
        let mut connected = 0usize;
        while connected + 1 < pp_size {
            let (mut sock, addr) = listener.accept()?;
            let _ = sock.set_nodelay(true);
            let _ = sock.set_read_timeout(Some(Duration::from_secs(300)));
            let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));
            let (tag, payload) = read_frame(&mut sock)?;
            if tag != TAG_PD_HELLO {
                bail!("unexpected PD sideband tag {tag} from {addr}");
            }
            let mut r = WireReader::new(&payload);
            let stage = r.u32()? as usize;
            let stage_tp = r.u32()? as usize;
            if stage == 0 || stage >= pp_size || stage_tp != tp_size {
                bail!(
                    "invalid PD sideband hello from {addr}: stage={stage}/{pp_size} tp={stage_tp}/{tp_size}"
                );
            }
            if peers[stage].is_some() {
                bail!("duplicate PD sideband connection for stage {stage}");
            }
            info!(stage, %addr, "PD sideband stage connected");
            peers[stage] = Some(sock);
            connected += 1;
        }
        let mut ordered = Vec::with_capacity(pp_size.saturating_sub(1));
        for (s, p) in peers.iter_mut().enumerate().take(pp_size).skip(1) {
            let sock = p
                .take()
                .ok_or_else(|| anyhow::anyhow!("missing PD sideband socket for stage {s}"))?;
            ordered.push(sock);
        }
        Ok(Arc::new(Self {
            stage0_xfer,
            peer_ctrl: Mutex::new(ordered),
            pp_size,
            tp_size,
            dcp_size,
            block_size,
            has_dspark,
        }))
    }

    #[inline]
    pub fn pp_size(&self) -> usize {
        self.pp_size
    }

    #[inline]
    pub fn tp_size(&self) -> usize {
        self.tp_size
    }

    #[inline]
    pub fn dcp_size(&self) -> usize {
        self.dcp_size
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub fn has_dspark(&self) -> bool {
        self.has_dspark
    }

    /// Connects all `pp_size * tp_size` 2-rank IB NCCL communicators across all stages in parallel.
    pub fn connect_peer(
        &self,
        peer_id: u64,
        is_prefill: bool,
        stage_uids: &[Vec<[u8; ONECAT_NCCL_ID_BYTES]>],
    ) -> Result<()> {
        if stage_uids.len() != self.pp_size {
            bail!(
                "PdClusterTransport::connect_peer expected {} stage UID sets, got {}",
                self.pp_size,
                stage_uids.len()
            );
        }
        let mut peers = self
            .peer_ctrl
            .lock()
            .map_err(|_| anyhow::anyhow!("PD peer_ctrl mutex poisoned"))?;

        for (idx, sock) in peers.iter_mut().enumerate() {
            let stage = idx + 1;
            let payload = encode_pd_connect(peer_id, is_prefill, &stage_uids[stage]);
            write_frame(sock, TAG_PD_CONNECT, &payload)
                .with_context(|| format!("failed sending TAG_PD_CONNECT to stage {stage}"))?;
        }

        // Run Stage 0 IB connect concurrently with Stages 1..PP-1, then collect ACKs!
        let s0_res = self
            .stage0_xfer
            .connect_peer(peer_id, is_prefill, &stage_uids[0]);

        let mut first_err = s0_res.err();
        for (idx, sock) in peers.iter_mut().enumerate() {
            let stage = idx + 1;
            match read_pd_ack(sock) {
                Ok(_) => {}
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e.context(format!("PD connect failed on stage {stage}")));
                    }
                }
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(())
    }

    /// Disconnects `peer_id` across all PP stages cleanly.
    pub fn disconnect_peer(&self, peer_id: u64) -> Result<()> {
        let mut peers = self
            .peer_ctrl
            .lock()
            .map_err(|_| anyhow::anyhow!("PD peer_ctrl mutex poisoned"))?;
        let mut w = WireWriter::with_capacity(8);
        w.u64(peer_id);
        for sock in peers.iter_mut() {
            let _ = write_frame(sock, TAG_PD_DISCONNECT, &w.buf);
        }
        let _ = self.stage0_xfer.disconnect_peer(peer_id);
        for sock in peers.iter_mut() {
            let _ = read_pd_ack(sock);
        }
        Ok(())
    }

    /// Executes one full cross-cluster IB RDMA KV + slot-state transfer across ALL stages in parallel.
    pub fn transfer_kv_and_slot(
        &self,
        peer_id: u64,
        is_send: bool,
        state_slot: i32,
        include_dspark: bool,
        vblocks: &[i32],
    ) -> Result<PdClusterTransferReport> {
        let t0 = Instant::now();
        let mut peers = self
            .peer_ctrl
            .lock()
            .map_err(|_| anyhow::anyhow!("PD peer_ctrl mutex poisoned"))?;
        let payload = encode_pd_transfer(peer_id, is_send, state_slot, include_dspark, vblocks);
        for (idx, sock) in peers.iter_mut().enumerate() {
            let stage = idx + 1;
            write_frame(sock, TAG_PD_TRANSFER, &payload)
                .with_context(|| format!("failed sending TAG_PD_TRANSFER to stage {stage}"))?;
        }

        let s0_res = self.stage0_xfer.transfer_kv_and_slot(
            peer_id,
            is_send,
            state_slot,
            include_dspark,
            vblocks.to_vec(),
        );
        let mut total_bytes = 0u64;
        let mut first_err: Option<anyhow::Error> = None;
        match s0_res {
            Ok(st) => total_bytes = total_bytes.saturating_add(st.bytes),
            Err(e) => first_err = Some(e),
        }

        for (idx, sock) in peers.iter_mut().enumerate() {
            let stage = idx + 1;
            match read_pd_ack(sock) {
                Ok(bytes) => total_bytes = total_bytes.saturating_add(bytes),
                Err(e) => {
                    if first_err.is_none() {
                        first_err = Some(e.context(format!("PD transfer failed on stage {stage}")));
                    }
                }
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(PdClusterTransferReport {
            total_bytes,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        })
    }

    /// Signals shutdown to Stages `1..PP-1` sideband workers and joins Stage 0's `PdStageXferPool`.
    pub fn shutdown(&self) {
        if let Ok(mut peers) = self.peer_ctrl.lock() {
            for sock in peers.iter_mut() {
                let _ = write_frame(sock, TAG_PD_SHUTDOWN, &[]);
            }
            peers.clear();
        }
        self.stage0_xfer.shutdown();
    }
}

/// Spawns the non-zero PP stage sideband PD control loop (`onecat-pp{stage}-pd-ctrl`).
pub(crate) fn spawn_stage_pd_ctrl_worker(
    pp_stage: usize,
    pp_master: &str,
    xfer_pool: Arc<PdStageXferPool>,
) -> Result<JoinHandle<()>> {
    let addr = pd_ctrl_master_addr(pp_master)?;
    let tp_size = xfer_pool.tp_size();
    let mut sock = connect_with_retry(&addr, Duration::from_secs(120))
        .with_context(|| format!("stage {pp_stage} failed connecting to PD sideband {addr}"))?;
    let _ = sock.set_nodelay(true);
    let mut hello = WireWriter::with_capacity(8);
    hello.u32(pp_stage as u32);
    hello.u32(tp_size as u32);
    write_frame(&mut sock, TAG_PD_HELLO, &hello.buf)?;

    thread::Builder::new()
        .name(format!("onecat-pp{pp_stage}-pd-ctrl"))
        .spawn(move || {
            loop {
                let (tag, payload) = match read_frame(&mut sock) {
                    Ok(f) => f,
                    Err(e) => {
                        warn!(pp_stage, error = %e, "PD sideband socket closed");
                        break;
                    }
                };
                match tag {
                    TAG_PD_SHUTDOWN => {
                        info!(pp_stage, "PD sideband received TAG_PD_SHUTDOWN");
                        break;
                    }
                    TAG_PD_CONNECT => {
                        let res =
                            decode_pd_connect(&payload).and_then(|(peer_id, is_prefill, uids)| {
                                xfer_pool.connect_peer(peer_id, is_prefill, &uids)
                            });
                        if send_pd_ack(&mut sock, res.map(|()| (0, 0))).is_err() {
                            break;
                        }
                    }
                    TAG_PD_DISCONNECT => {
                        let res = WireReader::new(&payload)
                            .u64()
                            .and_then(|peer_id| xfer_pool.disconnect_peer(peer_id));
                        if send_pd_ack(&mut sock, res.map(|()| (0, 0))).is_err() {
                            break;
                        }
                    }
                    TAG_PD_TRANSFER => {
                        let res = decode_pd_transfer(&payload).and_then(
                            |(peer_id, is_send, state_slot, include_dspark, vblocks)| {
                                xfer_pool
                                    .transfer_kv_and_slot(
                                        peer_id,
                                        is_send,
                                        state_slot,
                                        include_dspark,
                                        vblocks,
                                    )
                                    .map(|st| (st.bytes, st.elapsed_us))
                            },
                        );
                        if send_pd_ack(&mut sock, res).is_err() {
                            break;
                        }
                    }
                    other => {
                        let _ = send_pd_ack(
                            &mut sock,
                            Err(anyhow::anyhow!("unexpected PD sideband tag {other}")),
                        );
                        break;
                    }
                }
            }
        })
        .with_context(|| format!("failed spawning PD sideband worker for stage {pp_stage}"))
}

fn encode_pd_connect(
    peer_id: u64,
    is_prefill: bool,
    uids: &[[u8; ONECAT_NCCL_ID_BYTES]],
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(16 + uids.len() * ONECAT_NCCL_ID_BYTES);
    w.u64(peer_id);
    w.u8(u8::from(is_prefill));
    w.u32(uids.len() as u32);
    for u in uids {
        w.buf.extend_from_slice(u);
    }
    w.buf
}

fn decode_pd_connect(payload: &[u8]) -> Result<(u64, bool, Vec<[u8; ONECAT_NCCL_ID_BYTES]>)> {
    let mut r = WireReader::new(payload);
    let peer_id = r.u64()?;
    let is_prefill = r.u8()? != 0;
    let count = r.u32()? as usize;
    let mut uids = Vec::with_capacity(count);
    for _ in 0..count {
        let bytes = r.take(ONECAT_NCCL_ID_BYTES)?;
        let mut arr = [0u8; ONECAT_NCCL_ID_BYTES];
        arr.copy_from_slice(bytes);
        uids.push(arr);
    }
    Ok((peer_id, is_prefill, uids))
}

fn encode_pd_transfer(
    peer_id: u64,
    is_send: bool,
    state_slot: i32,
    include_dspark: bool,
    vblocks: &[i32],
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(20 + vblocks.len() * 4);
    w.u64(peer_id);
    w.u8(u8::from(is_send));
    w.i32(state_slot);
    w.u8(u8::from(include_dspark));
    w.vec_i32(vblocks);
    w.buf
}

fn decode_pd_transfer(payload: &[u8]) -> Result<(u64, bool, i32, bool, Vec<i32>)> {
    let mut r = WireReader::new(payload);
    let peer_id = r.u64()?;
    let is_send = r.u8()? != 0;
    let state_slot = r.i32()?;
    let include_dspark = r.u8()? != 0;
    let vblocks = r.vec_i32()?;
    Ok((peer_id, is_send, state_slot, include_dspark, vblocks))
}

fn send_pd_ack(sock: &mut TcpStream, res: Result<(u64, u64)>) -> Result<()> {
    match res {
        Ok((bytes, elapsed_us)) => {
            let mut w = WireWriter::with_capacity(17);
            w.u8(1);
            w.u64(bytes);
            w.u64(elapsed_us);
            write_frame(sock, TAG_PD_ACK, &w.buf)
        }
        Err(e) => {
            let msg = e.to_string();
            let mut w = WireWriter::with_capacity(5 + msg.len());
            w.u8(0);
            w.u32(msg.len() as u32);
            w.buf.extend_from_slice(msg.as_bytes());
            write_frame(sock, TAG_PD_ACK, &w.buf)
        }
    }
}

fn read_pd_ack(sock: &mut TcpStream) -> Result<u64> {
    let (tag, payload) = read_frame(sock)?;
    if tag != TAG_PD_ACK {
        bail!("expected TAG_PD_ACK, got tag {tag}");
    }
    let mut r = WireReader::new(&payload);
    let ok = r.u8()? != 0;
    if ok {
        let bytes = r.u64()?;
        let _elapsed_us = r.u64()?;
        Ok(bytes)
    } else {
        let len = r.u32()? as usize;
        let msg = String::from_utf8_lossy(r.take(len)?).into_owned();
        bail!("remote PD stage error: {msg}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pd_ctrl_port_and_codec_roundtrip() {
        assert_eq!(pd_ctrl_port(None).unwrap(), 29501);
        assert_eq!(pd_ctrl_port(Some("127.0.0.1:29500")).unwrap(), 29501);
        assert_eq!(
            pd_ctrl_master_addr("127.0.0.1:29500").unwrap(),
            "127.0.0.1:29501"
        );

        let uids = vec![[0x5Au8; ONECAT_NCCL_ID_BYTES]; 4];
        let enc = encode_pd_connect(77, true, &uids);
        let (pid, pre, dec_uids) = decode_pd_connect(&enc).unwrap();
        assert_eq!(pid, 77);
        assert!(pre);
        assert_eq!(dec_uids, uids);

        let vblks = vec![10, 11, 14, 15, 22];
        let enc_t = encode_pd_transfer(99, false, 5, true, &vblks);
        let (t_pid, t_send, t_slot, t_ds, t_vb) = decode_pd_transfer(&enc_t).unwrap();
        assert_eq!(
            (t_pid, t_send, t_slot, t_ds, t_vb),
            (99, false, 5, true, vblks)
        );
    }
}
