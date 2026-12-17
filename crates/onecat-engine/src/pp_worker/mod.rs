// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Multi-Node Pipeline-Parallel (PP4 x TP4) Stage Coordinator & Worker.
//
// Coordinates TCP per-link ncclUniqueId rendezvous + full-duplex non-blocking step dispatch +
// double-buffered `[2]` rank-0 IB NCCL P2P activation handoff + local NVLink P2P TP4 broadcast
// across 4 cluster nodes over 56G FDR IB.

mod adaptive_verify;
mod block_table_sync;
mod coordinator;
mod dspark;
mod ib_ring;
pub(crate) mod pd_ctrl;
mod pd_xfer;
mod pipeline;
#[cfg(test)]
mod pipeline_tests;
mod prefill_pipe;
mod radix_sync;
mod stage_sparse_state;
mod stage_step;
mod stage_step_pack;
mod stage_step_spec;
mod stage_worker;
mod stage_worker_init;
mod wire;
mod wire_codec;
mod wire_ext;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use onecat_ops::{ONECAT_NCCL_ID_BYTES, probe_all_devices, verify_abi_version};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use tracing::{error, info, warn};

pub(crate) use self::coordinator::{PpClusterGeometry, PpCoordinator};
pub use self::pd_ctrl::{PdClusterTransferReport, PdClusterTransport};
#[allow(unused_imports)]
pub(crate) use self::wire::{PpStepResult, PpStepWire, PrefixControlDelta};

use self::block_table_sync::SlotBlockTableSync;
use self::stage_worker::LocalPpStagePool;
use self::wire::{
    PpWireFrame, REPLY_STATUS_ERR, TAG_CLUSTER_READY, TAG_HELLO, TAG_NCCL_INIT, TAG_SHUTDOWN,
    TAG_STAGE_READY, TAG_STEP, TAG_TOKENS, WireWriter, connect_with_retry, read_frame, write_frame,
};

// ============================================================================
// Non-Zero PP Stage Worker Entrypoint (`--pp > 1 --pp-stage 1..PP-1`)
// ============================================================================

/// Entrypoint for non-zero PP stage worker nodes (`--pp > 1 --pp-stage <1..PP-1> --pp-master <ip:port>`).
pub fn run_pp_worker(config: EngineConfig) -> Result<()> {
    run_pp_worker_with_scheduler_config(config, onecat_plan::SchedulerPolicyConfig::default())
}

/// Entrypoint for non-zero PP stage worker nodes with explicit [`onecat_plan::SchedulerPolicyConfig`].
pub fn run_pp_worker_with_scheduler_config(
    config: EngineConfig,
    scheduler_policy: onecat_plan::SchedulerPolicyConfig,
) -> Result<()> {
    let t_total = Instant::now();
    let t_boot = Instant::now();

    if config.pp_size < 2 || config.pp_stage == 0 || config.pp_stage >= config.pp_size {
        bail!(
            "invalid PP worker config: pp_stage={} pp_size={}",
            config.pp_stage,
            config.pp_size
        );
    }
    let master_str = config
        .pp_master
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--pp-master <ip:port> is required for PP worker"))?;

    let abi = verify_abi_version()?;
    let hw_infos = probe_all_devices()?;
    let model_cfg = ModelConfig::from_engine_config(&config)?;
    let plan = SM70ExecutionPlan::resolve_with_scheduler_config(
        &config,
        &hw_infos,
        &model_cfg,
        model_cfg.dcp_enabled,
        scheduler_policy,
    )?;
    plan.print_manifest();
    info!(
        abi_version = abi,
        pp_stage = config.pp_stage,
        pp_size = config.pp_size,
        master = %master_str,
        "booting multi-node PP worker"
    );

    let mut master = connect_with_retry(master_str, Duration::from_secs(120))?;
    let _ = master.set_nodelay(true);

    let mut hello = WireWriter::with_capacity(12);
    hello.u32(config.pp_stage as u32);
    hello.u32(config.tp_size as u32);
    hello.u32(config.pp_size as u32);
    write_frame(&mut master, TAG_HELLO, &hello.buf)?;

    let num_links = config.pp_size - 1;
    let expected_bytes = num_links * ONECAT_NCCL_ID_BYTES;
    let (tag, uid_payload) = read_frame(&mut master)?;
    if tag != TAG_NCCL_INIT || uid_payload.len() != expected_bytes {
        bail!(
            "expected TAG_NCCL_INIT ({expected_bytes} bytes for {num_links} PP links), got tag={tag} len={}",
            uid_payload.len()
        );
    }
    let link_uids: Vec<[u8; ONECAT_NCCL_ID_BYTES]> =
        uid_payload.as_chunks::<ONECAT_NCCL_ID_BYTES>().0.to_vec();

    let mut pool = LocalPpStagePool::start(&config, &model_cfg, &plan, &link_uids, t_boot)?;
    write_frame(&mut master, TAG_STAGE_READY, &pool.report.encode())?;

    let (ctag, _cpayload) = read_frame(&mut master)?;
    if ctag != TAG_CLUSTER_READY {
        bail!("expected TAG_CLUSTER_READY from master, got tag {ctag}");
    }

    let pd_ctrl_handle = if plan.scheduler.pd_role.is_disaggregated() {
        let xfer_pool = pool.pd_xfer_pool().ok_or_else(|| {
            anyhow::anyhow!(
                "PP stage {} missing PdStageXferPool in {:?} mode",
                config.pp_stage,
                plan.scheduler.pd_role
            )
        })?;
        Some(pd_ctrl::spawn_stage_pd_ctrl_worker(
            config.pp_stage,
            master_str,
            xfer_pool,
        )?)
    } else {
        None
    };

    let pp_stage = config.pp_stage;
    let is_last_stage = pp_stage + 1 == config.pp_size;
    println!(
        "[1Cat-vLLM {} PP STAGE {}/{} READY] boot_s={:.3} pread_h2d_s={:.3} broadcast_s={:.3} graph_s={:.3} total_s={:.3} buckets={:?} verify_shapes={:?}",
        env!("CARGO_PKG_VERSION"),
        pp_stage,
        config.pp_size,
        pool.report.boot_s,
        pool.report.pread_h2d_s,
        pool.report.broadcast_s,
        pool.report.graph_s,
        t_total.elapsed().as_secs_f64(),
        pool.report.captured_buckets,
        pool.report.captured_verify_shapes
    );

    // Split TCP reading from step reply collection so incoming `TAG_STEP` frames immediately feed
    // the non-blocking `PpIbRecvWorker` (`ncclRecv` for micro-batch `m+1` overlaps 100% with GPU
    // compute of `m` and `ncclSend` of `m-1`) while the reply thread streams `TAG_TOKENS` full-duplex.
    let collector = pool.take_reply_collector()?;
    let reply_shared = pool.ib_recv_shared();
    let mut master_tx = if is_last_stage {
        Some(
            master
                .try_clone()
                .context("failed cloning PP master TCP stream for full-duplex replies")?,
        )
    } else {
        None
    };
    let master_wake = master.try_clone().ok();
    let (pending_tx, pending_rx) = std_mpsc::channel::<u32>();
    let worker_failed = Arc::new(AtomicBool::new(false));
    let failed_c = Arc::clone(&worker_failed);
    let reply_handle = std::thread::Builder::new()
        .name(format!("onecat-pp{pp_stage}-reply"))
        .spawn(move || {
            while let Ok(mb_id) = pending_rx.recv() {
                match collector.collect_next() {
                    Ok(reply) => {
                        if let Some(ref mut sock) = master_tx
                            && let Err(e) =
                                write_frame(sock, TAG_TOKENS, &reply.encode_tagged(mb_id))
                        {
                            error!(
                                pp_stage,
                                error = %e,
                                "PP final stage failed sending TAG_TOKENS reply"
                            );
                            failed_c.store(true, Ordering::Release);
                            if let Some(ref shared) = reply_shared {
                                shared.abort(&e.to_string());
                            }
                            if let Some(ref wake) = master_wake {
                                let _ = wake.shutdown(std::net::Shutdown::Both);
                            }
                            break;
                        }
                    }
                    Err(e) => {
                        error!(pp_stage, error = %e, "PP stage step execution failed");
                        failed_c.store(true, Ordering::Release);
                        if let Some(ref shared) = reply_shared {
                            shared.abort(&e.to_string());
                        }
                        if let Some(ref mut sock) = master_tx {
                            let msg = e.to_string();
                            let mut w = WireWriter::with_capacity(8 + msg.len());
                            w.u8(REPLY_STATUS_ERR);
                            w.u32(msg.len() as u32);
                            w.buf.extend_from_slice(msg.as_bytes());
                            let _ = write_frame(sock, TAG_TOKENS, &w.buf);
                        }
                        if let Some(ref wake) = master_wake {
                            let _ = wake.shutdown(std::net::Shutdown::Both);
                        }
                        break;
                    }
                }
            }
        })
        .with_context(|| format!("failed spawning PP stage {pp_stage} reply collector thread"))?;

    let mut reader_aborted = false;
    let mut loop_err: Option<anyhow::Error> = None;
    let mut bt_rx_sync = SlotBlockTableSync::default();
    let block_size = plan.block_size.max(1);
    loop {
        if worker_failed.load(Ordering::Acquire) {
            break;
        }
        let (tag, payload) = match read_frame(&mut master) {
            Ok(f) => f,
            Err(e) => {
                warn!(pp_stage, error = %e, "PP master connection closed; exiting");
                reader_aborted = true;
                break;
            }
        };
        match tag {
            TAG_SHUTDOWN => {
                info!(pp_stage, "received TAG_SHUTDOWN from PP master");
                break;
            }
            TAG_STEP => match PpWireFrame::decode_with_bt_deltas(&payload).and_then(
                |(mut decoded, bt_deltas)| {
                    bt_rx_sync.apply_or_record(&mut decoded.step.input, &bt_deltas, block_size)?;
                    Ok(decoded)
                },
            ) {
                Ok(decoded) => {
                    let frame = Arc::new(decoded);
                    match pool.submit_local_step(frame) {
                        Ok(mb_id) => {
                            if pending_tx.send(mb_id).is_err() {
                                reader_aborted = true;
                                break;
                            }
                        }
                        Err(e) => {
                            error!(pp_stage, error = %e, "failed submitting PP stage step");
                            reader_aborted = true;
                            loop_err = Some(e);
                            break;
                        }
                    }
                }
                Err(e) => {
                    reader_aborted = true;
                    loop_err = Some(e);
                    break;
                }
            },
            other => {
                reader_aborted = true;
                loop_err = Some(anyhow::anyhow!(
                    "unexpected PP frame tag {other} on stage {pp_stage}"
                ));
                break;
            }
        }
    }

    let abnormal_exit =
        reader_aborted || loop_err.is_some() || worker_failed.load(Ordering::Acquire);
    // Bound teardown on BOTH abnormal exit (5s) and TAG_SHUTDOWN (10s) so an in-flight
    // peer IB send (`ncclSend` -> dead downstream stage) can never hang `pool.shutdown()`.
    let exit_code = i32::from(abnormal_exit);
    let timeout_secs = if abnormal_exit { 5 } else { 10 };
    let _ = std::thread::Builder::new()
        .name(format!("onecat-pp{pp_stage}-exit-wd"))
        .spawn(move || {
            std::thread::sleep(Duration::from_secs(timeout_secs));
            error!(
                pp_stage,
                timeout_secs, "PP stage teardown timed out; forcing process exit to release VRAM"
            );
            std::process::exit(exit_code);
        });
    if reader_aborted {
        pool.abort_ib_recv("PP worker reader stopped");
    }
    drop(pending_tx);
    let _ = reply_handle.join();
    if let Some(h) = pd_ctrl_handle {
        let _ = h.join();
    }
    pool.shutdown();
    if let Some(e) = loop_err {
        return Err(e);
    }
    if worker_failed.load(Ordering::Acquire) {
        bail!("PP stage {pp_stage} worker exited after step execution error");
    }
    Ok(())
}

/// Prevents 62 GiB host page-cache LRU thrashing when 4 TP ranks stream ~70 GiB total:
/// keeps `rank{0,1,2}.1cw` (~52 GiB) pinned hot in RAM while continuously evicting only
/// `rank3.1cw` (~17 GiB) via `onecat_ops::host::fadvise_dontneed`.
struct RankCacheEvictor {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl RankCacheEvictor {
    #[cfg(target_os = "linux")]
    fn maybe_start(pack_dir: &std::path::Path, rank: usize, world_size: usize) -> Option<Self> {
        use onecat_weights::WeightArena;

        if world_size < 4 || rank + 1 != world_size {
            return None;
        }
        // Only needed when host RAM is too small to cache all 4 rank files (~70 GiB) at once.
        let mem_gib = host_mem_total_gib();
        if mem_gib == 0 || mem_gib >= 80 {
            return None;
        }
        let path = WeightArena::rank_file_path(pack_dir, rank);
        let file = std::fs::File::open(&path).ok()?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);

        onecat_ops::host::fadvise_dontneed(&file, 0, 0);

        let handle = std::thread::Builder::new()
            .name(format!("onecat-fadv-r{rank}"))
            .spawn(move || {
                while !stop_c.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(120));
                    onecat_ops::host::fadvise_dontneed(&file, 0, 0);
                }
                onecat_ops::host::fadvise_dontneed(&file, 0, 0);
            })
            .ok()?;

        Some(Self {
            stop,
            handle: Some(handle),
        })
    }

    #[cfg(not(target_os = "linux"))]
    fn maybe_start(_pack_dir: &std::path::Path, _rank: usize, _world_size: usize) -> Option<Self> {
        None
    }
}

impl Drop for RankCacheEvictor {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

#[cfg(target_os = "linux")]
fn host_mem_total_gib() -> u64 {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return 0;
    };
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:")
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<u64>()
        {
            return kb / (1024 * 1024);
        }
    }
    0
}
