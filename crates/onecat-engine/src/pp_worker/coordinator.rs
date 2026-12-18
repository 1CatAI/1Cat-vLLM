// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Stage 0 Pipeline-Parallel Coordinator Client & Cluster Handshake.

use std::collections::VecDeque;
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use onecat_models::deepseek_v41::DSPARK_BLOCK_SIZE;
use onecat_ops::ONECAT_NCCL_ID_BYTES;
use onecat_ops::comm as ops_comm;
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use tracing::info;

use crate::engine::StartupBreakdown;

use super::adaptive_verify::{STAGING_BLOCKS_PER_SLOT, SpecSlotState};
use super::block_table_sync::SlotBlockTableSync;
use super::pd_ctrl::PdClusterTransport;
use super::radix_sync::DistributedRadixTracker;
use super::stage_worker::LocalPpStagePool;
use super::wire::{
    PpStepWire, PpWireFrame, PrefixControlDelta, StageReadyReport, StageStepReply,
    TAG_CLUSTER_READY, TAG_HELLO, TAG_NCCL_INIT, TAG_SHUTDOWN, TAG_STAGE_READY, TAG_STEP,
    TAG_TOKENS, WireReader, WireWriter, parse_master_port, read_frame, write_frame,
};

#[derive(Debug, Clone)]
pub(super) struct InFlightSeq {
    pub(super) slot: i32,
    pub(super) pos: i32,
    pub(super) tok: i32,
}

#[derive(Debug, Clone)]
pub(super) struct InFlightMb {
    pub(super) micro_batch_id: u32,
    pub(super) verify_k: usize,
    pub(super) seqs: Vec<InFlightSeq>,
}

#[inline]
pub(super) fn is_dsv41_eos(tok: i32) -> bool {
    tok == 1 || tok == 128805
}

pub(crate) struct PpClusterGeometry {
    pub(crate) usable_kv_blocks: usize,
    pub(crate) usable_gdn_slots: usize,
    pub(crate) num_prefix_slots: usize,
    pub(crate) captured_buckets: Vec<usize>,
    pub(crate) graph_max_kv_len: i32,
    pub(crate) has_vision_tower: bool,
    pub(crate) pd_transport: Option<Arc<PdClusterTransport>>,
}

pub(crate) struct PpCoordinator {
    pub(super) stage0_pool: LocalPpStagePool,
    pub(super) peer_streams: Vec<TcpStream>, // ordered [stage 1, stage 2, ..., stage pp_size - 1]
    pub(super) pp_size: usize,
    pub(super) dcp_size: usize,
    pub(super) vocab_size: usize,
    pub(super) block_size: usize,
    pub(super) graph_max_kv_len: i32,
    pub(super) captured_buckets: Vec<usize>,
    pub(super) captured_verify_shapes: Vec<(usize, usize)>,
    pub(super) dspark_enabled: bool,
    pub(super) spec_dynamic: bool,
    pub(super) staging_base: i32,
    pub(super) staging_per_slot: usize,
    pub(super) spec_slots: Vec<SpecSlotState>,
    pub(super) in_flight: VecDeque<InFlightMb>,
    pub(super) in_flight_prefill_replies: usize,
    pub(super) in_flight_prefill_slots: Vec<i32>,
    pub(super) pending_commit_slots: Vec<i32>,
    pub(super) pending_commit_accept_idx: Vec<i32>,
    pub(super) pending_kv_copy_src: Vec<i32>,
    pub(super) pending_kv_copy_dst: Vec<i32>,
    pub(super) radix_tracker: DistributedRadixTracker,
    pub(super) pending_prefix_deltas: Vec<PrefixControlDelta>,
    pub(super) bt_tx_sync: SlotBlockTableSync,
    pub(super) dspark_rounds: u64,
    pub(super) dspark_accepted_tokens: u64,
    /// Replies of stage 0 when it is the final stage (`pp_size == 1`), in submission order.
    pub(super) local_replies: VecDeque<Vec<u8>>,
    shutdown_sent: bool,
}

/// Next `TAG_TOKENS` reply payload of the final PP stage: read from its socket, or, when stage 0
/// is the final stage (no downstream peers), taken from the replies stage 0 queued itself.
pub(super) fn next_final_reply(
    peer_streams: &mut [TcpStream],
    local_replies: &mut VecDeque<Vec<u8>>,
) -> Result<Vec<u8>> {
    let Some(last_sock) = peer_streams.last_mut() else {
        return local_replies
            .pop_front()
            .ok_or_else(|| anyhow::anyhow!("final PP stage reply queue is empty"));
    };
    let (tag, reply) = read_frame(last_sock)?;
    if tag != TAG_TOKENS {
        bail!("expected TAG_TOKENS from final PP stage, got tag {tag}");
    }
    Ok(reply)
}

impl PpCoordinator {
    pub(crate) fn start(
        config: &EngineConfig,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
    ) -> Result<(Self, StartupBreakdown, PpClusterGeometry)> {
        let t_total = Instant::now();
        let t_boot = Instant::now();
        let pp_size = config.pp_size;
        if pp_size < 1 || config.pp_stage != 0 {
            bail!(
                "PpCoordinator requires pp_size >= 1 and pp_stage == 0 (got {}/{})",
                config.pp_stage,
                pp_size
            );
        }

        // `pp_size == 1`: stage 0 is the final stage itself (DSpark5 on one TP node); no peers.
        let listener = if pp_size > 1 {
            let bind_port = parse_master_port(config.pp_master.as_deref())?;
            let bind_addr = format!("0.0.0.0:{bind_port}");
            Some(TcpListener::bind(&bind_addr).with_context(|| {
                format!("Stage 0 failed to bind PP master TCP socket {bind_addr}")
            })?)
        } else {
            None
        };
        let pd_listener = if plan.scheduler.pd_role.is_disaggregated() {
            Some(PdClusterTransport::bind_listener(
                config.pp_master.as_deref(),
            )?)
        } else {
            None
        };
        info!(
            pp_size,
            tp_size = config.tp_size,
            "PP Stage 0 listening for downstream stages 1..{}",
            pp_size - 1
        );

        let num_links = pp_size - 1;
        let mut link_uids = Vec::with_capacity(num_links);
        let mut link_uids_wire = Vec::with_capacity(num_links * ONECAT_NCCL_ID_BYTES);
        for _ in 0..num_links {
            let uid = ops_comm::get_nccl_unique_id()?;
            link_uids_wire.extend_from_slice(&uid);
            link_uids.push(uid);
        }

        let mut peers: Vec<Option<TcpStream>> = (0..pp_size).map(|_| None).collect();
        let mut connected = 0usize;
        while let Some(listener) = listener.as_ref()
            && connected < pp_size - 1
        {
            let (mut sock, addr) = listener.accept()?;
            let _ = sock.set_nodelay(true);
            let _ = sock.set_read_timeout(Some(Duration::from_secs(600)));
            let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));
            let (tag, payload) = read_frame(&mut sock)?;
            if tag != TAG_HELLO {
                bail!("unexpected handshake tag {tag} from {addr}");
            }
            let mut r = WireReader::new(&payload);
            let peer_stage = r.u32()? as usize;
            let peer_tp = r.u32()? as usize;
            let peer_pp = r.u32()? as usize;
            if peer_stage == 0 || peer_stage >= pp_size || peer_pp != pp_size {
                bail!(
                    "invalid PP peer hello from {addr}: stage={peer_stage} pp={peer_pp} (expected 1..{} / {})",
                    pp_size - 1,
                    pp_size
                );
            }
            if peer_tp != config.tp_size {
                bail!(
                    "TP mismatch from stage {peer_stage}: got tp={peer_tp}, expected {}",
                    config.tp_size
                );
            }
            if peers[peer_stage].is_some() {
                bail!("duplicate connection for PP stage {peer_stage} from {addr}");
            }
            info!(peer_stage, %addr, "PP stage connected");
            peers[peer_stage] = Some(sock);
            connected += 1;
        }

        let mut peer_streams = Vec::with_capacity(pp_size.saturating_sub(1));
        for (s, peer) in peers.iter_mut().enumerate().take(pp_size).skip(1) {
            let sock = peer
                .take()
                .ok_or_else(|| anyhow::anyhow!("missing TCP connection for PP stage {s}"))?;
            peer_streams.push(sock);
        }

        // Broadcast the per-link 2-rank IB NCCL unique IDs (`pp_size - 1` links) immediately.
        for sock in &mut peer_streams {
            write_frame(sock, TAG_NCCL_INIT, &link_uids_wire)?;
        }

        // Start Stage 0's local TP4 pool (runs per-link IB NCCL init + .1cw load + CUDA Graph
        // capture in parallel with Stages 1..PP-1!).
        let stage0_pool = LocalPpStagePool::start(config, model_cfg, plan, &link_uids, t_boot)?;

        // Collect StageReadyReport from Stages 1..PP-1.
        let mut all_reports = vec![stage0_pool.report.clone()];
        for (idx, sock) in peer_streams.iter_mut().enumerate() {
            let stage_id = idx + 1;
            let (tag, payload) = read_frame(sock).with_context(|| {
                format!("failed reading TAG_STAGE_READY from PP stage {stage_id}")
            })?;
            if tag != TAG_STAGE_READY {
                bail!("expected TAG_STAGE_READY from stage {stage_id}, got tag {tag}");
            }
            let rep = StageReadyReport::decode(&payload)?;
            info!(
                stage = stage_id,
                usable_kv_blocks = rep.usable_kv_blocks,
                pread_h2d_s = format!("{:.3}", rep.pread_h2d_s),
                graph_s = format!("{:.3}", rep.graph_s),
                buckets = ?rep.captured_buckets,
                "PP stage ready"
            );
            all_reports.push(rep);
        }

        let raw_usable_kv_blocks = all_reports
            .iter()
            .map(|r| r.usable_kv_blocks)
            .min()
            .unwrap_or(16);
        let usable_gdn_slots = all_reports
            .iter()
            .map(|r| r.usable_gdn_slots)
            .min()
            .unwrap_or(plan.max_concurrency);
        let num_prefix_slots = all_reports
            .iter()
            .map(|r| r.num_prefix_slots)
            .min()
            .unwrap_or(0);
        let graph_max_kv_len = all_reports
            .iter()
            .map(|r| r.graph_max_kv_len)
            .min()
            .unwrap_or(16384);

        // Intersect captured CUDA Graph buckets & verify shapes across all stages so every node agrees!
        let mut captured_buckets = all_reports[0].captured_buckets.clone();
        for rep in &all_reports[1..] {
            captured_buckets.retain(|b| rep.captured_buckets.contains(b));
        }
        let mut captured_verify_shapes = all_reports[0].captured_verify_shapes.clone();
        for rep in &all_reports[1..] {
            captured_verify_shapes.retain(|s| rep.captured_verify_shapes.contains(s));
        }

        let dcp_size = plan.dcp_size.max(1);
        let dspark_enabled =
            config.mtp_steps > 0 && all_reports.last().is_some_and(|r| r.has_dspark);
        let num_spec_slots = usable_gdn_slots.max(plan.max_concurrency).max(16) + 2;
        let (staging_per_slot, staging_reserve) = if dspark_enabled {
            let ideal = num_spec_slots * STAGING_BLOCKS_PER_SLOT;
            let fallback = num_spec_slots * dcp_size.max(2);
            if raw_usable_kv_blocks > ideal + 16 {
                (STAGING_BLOCKS_PER_SLOT, ideal)
            } else if raw_usable_kv_blocks > fallback + 16 {
                (dcp_size.max(2), fallback)
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        };
        let usable_kv_blocks =
            (raw_usable_kv_blocks.saturating_sub(staging_reserve) / dcp_size) * dcp_size;
        let staging_base = usable_kv_blocks as i32;
        let dspark_enabled = dspark_enabled && staging_per_slot >= 2;

        let spec_dynamic = config.spec_dynamic && dspark_enabled;
        if dspark_enabled {
            info!(
                pp_size,
                spec_dynamic,
                verify_shapes = ?captured_verify_shapes,
                usable_kv_blocks,
                staging_base,
                staging_per_slot,
                staging_reserve,
                "DSpark5 PP speculative verification ENABLED"
            );
        }

        // Send final cluster handshake to Stages 1..PP-1.
        let mut ready_w = WireWriter::with_capacity(64);
        ready_w.u64(usable_kv_blocks as u64);
        ready_w.u32(captured_buckets.len() as u32);
        for &b in &captured_buckets {
            ready_w.u32(b as u32);
        }
        for sock in &mut peer_streams {
            write_frame(sock, TAG_CLUSTER_READY, &ready_w.buf)?;
            let _ = sock.set_read_timeout(Some(Duration::from_secs(300)));
            let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));
        }

        let pd_transport = if let Some(pd_lis) = pd_listener {
            let stage0_xfer = stage0_pool.pd_xfer_pool().ok_or_else(|| {
                anyhow::anyhow!(
                    "Stage 0 missing PdStageXferPool in {:?} mode",
                    plan.scheduler.pd_role
                )
            })?;
            Some(PdClusterTransport::accept_stages(
                pd_lis,
                stage0_xfer,
                pp_size,
                config.tp_size,
                dcp_size,
                plan.block_size.max(1),
                dspark_enabled,
            )?)
        } else {
            None
        };

        let boot_s = all_reports.iter().map(|r| r.boot_s).fold(0.0_f64, f64::max);
        let pread_h2d_s = all_reports
            .iter()
            .map(|r| r.pread_h2d_s)
            .fold(0.0_f64, f64::max);
        let broadcast_s = all_reports
            .iter()
            .map(|r| r.broadcast_s)
            .fold(0.0_f64, f64::max);
        let repack_s = all_reports
            .iter()
            .map(|r| r.repack_s)
            .fold(0.0_f64, f64::max);
        let graph_s = all_reports
            .iter()
            .map(|r| r.graph_s)
            .fold(0.0_f64, f64::max);
        let total_file_bytes: u64 = all_reports.iter().map(|r| r.total_file_bytes).sum();
        let aggregate_gb_per_s = if pread_h2d_s > 0.0 {
            (total_file_bytes as f64) / 1e9 / pread_h2d_s
        } else {
            0.0
        };
        let total_ready_s = t_total.elapsed().as_secs_f64();

        let mut mtp_captured_buckets = if dspark_enabled {
            captured_verify_shapes
                .iter()
                .map(|&(vb, vk)| vb * vk)
                .collect::<Vec<usize>>()
        } else {
            Vec::new()
        };
        mtp_captured_buckets.sort_unstable();
        mtp_captured_buckets.dedup();

        let startup = StartupBreakdown {
            boot_s,
            pread_h2d_s,
            broadcast_s,
            repack_s,
            graph_s,
            total_ready_s,
            total_file_bytes,
            aggregate_gb_per_s,
            captured_buckets: captured_buckets.clone(),
            mtp_steps: if dspark_enabled { DSPARK_BLOCK_SIZE } else { 0 },
            mtp_captured_buckets,
            kv_resident: Default::default(),
            lm_head_policy: plan.accel.lm_head.policy.as_str().to_string(),
            lm_head_reason: plan.accel.lm_head.reason.clone(),
        };

        let stage0_has_vision_tower = stage0_pool.has_vision_tower;
        Ok((
            Self {
                stage0_pool,
                peer_streams,
                pp_size,
                dcp_size,
                vocab_size: model_cfg.vocab_size,
                block_size: plan.block_size.max(1),
                graph_max_kv_len,
                captured_buckets: captured_buckets.clone(),
                captured_verify_shapes,
                dspark_enabled,
                spec_dynamic,
                staging_base,
                staging_per_slot,
                spec_slots: vec![SpecSlotState::default(); num_spec_slots],
                in_flight: VecDeque::new(),
                in_flight_prefill_replies: 0,
                in_flight_prefill_slots: Vec::new(),
                pending_commit_slots: Vec::new(),
                pending_commit_accept_idx: Vec::new(),
                pending_kv_copy_src: Vec::new(),
                pending_kv_copy_dst: Vec::new(),
                radix_tracker: DistributedRadixTracker::new(plan.block_size.max(1)),
                pending_prefix_deltas: Vec::new(),
                bt_tx_sync: SlotBlockTableSync::default(),
                dspark_rounds: 0,
                dspark_accepted_tokens: 0,
                local_replies: VecDeque::new(),
                shutdown_sent: false,
            },
            startup,
            PpClusterGeometry {
                usable_kv_blocks,
                usable_gdn_slots,
                num_prefix_slots,
                captured_buckets,
                graph_max_kv_len,
                has_vision_tower: stage0_has_vision_tower,
                pd_transport,
            },
        ))
    }

    #[inline]
    pub(crate) fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Reads the pending DSpark-5 initial draft tokens generated for `slot` at the end of prefill
    /// (used by disaggregated Prefill clusters to ship initial drafts alongside the first token).
    pub(crate) fn slot_pending_drafts(&self, slot: i32) -> Option<[i32; DSPARK_BLOCK_SIZE]> {
        if slot < 0 || (slot as usize) >= self.spec_slots.len() {
            return None;
        }
        self.spec_slots[slot as usize]
            .pending_drafts
            .map(|(_, _, d)| d)
    }

    /// Injects DSpark-5 initial drafts received from a remote Prefill cluster into Decode `slot`
    /// so Decode immediately enters Step-1 6-token CUDA-Graph verify with zero warmup step.
    pub(crate) fn inject_pd_initial_drafts(
        &mut self,
        slot: i32,
        pos: i32,
        first_token: i32,
        drafts: [i32; DSPARK_BLOCK_SIZE],
    ) {
        if !self.dspark_enabled || slot < 0 || (slot as usize) >= self.spec_slots.len() {
            return;
        }
        self.bt_tx_sync.release_slot(slot);
        let st = &mut self.spec_slots[slot as usize];
        st.clear();
        st.pending_drafts = Some((pos, first_token, drafts));
    }

    pub(super) fn record_radix_step(&mut self, step: &PpStepWire) {
        let deltas = self.radix_tracker.observe_step(step);
        if !deltas.is_empty() {
            self.pending_prefix_deltas.extend(deltas);
        }
    }

    /// Queues `ReleaseSeq` + `ReleaseSlot` deltas for a finished/cancelled/preempted PP slot,
    /// draining any in-flight micro-batch referencing `slot` and clearing its speculative state
    /// so `StageRadixReplica` and Stage-3 `SlotPenaltyHistory` stay strictly isolated.
    pub fn release_finished_slot(&mut self, slot: i32) {
        let _ = self.drain_in_flight_prefill();
        if self
            .in_flight
            .iter()
            .any(|mb| mb.seqs.iter().any(|s| s.slot == slot))
        {
            let _ = self.drain_in_flight();
        }
        if slot >= 0 && (slot as usize) < self.spec_slots.len() {
            self.spec_slots[slot as usize].clear();
        }
        self.bt_tx_sync.release_slot(slot);
        if let Some(delta) = self.radix_tracker.release_slot(slot) {
            self.pending_prefix_deltas.push(delta);
        }
        if slot >= 0
            && !self
                .pending_prefix_deltas
                .contains(&PrefixControlDelta::ReleaseSlot { slot })
        {
            self.pending_prefix_deltas
                .push(PrefixControlDelta::ReleaseSlot { slot });
        }
    }

    /// Serializes `frame` for downstream PP stages `1..P-1` using lockstep per-slot `block_table`
    /// delta compression (cutting 256K `C=32` TCP frames from 524 KB to ~120 bytes).
    pub(super) fn encode_frame_for_peers(&mut self, frame: &PpWireFrame) -> Vec<u8> {
        let bt_deltas = self
            .bt_tx_sync
            .encode_deltas(&frame.step.input, self.block_size);
        frame.encode_with_bt_deltas(bt_deltas.as_deref())
    }

    pub(super) fn take_prefix_deltas(&mut self) -> Vec<PrefixControlDelta> {
        std::mem::take(&mut self.pending_prefix_deltas)
    }

    pub(super) fn take_maintenance(&mut self) -> (Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>) {
        (
            std::mem::take(&mut self.pending_commit_slots),
            std::mem::take(&mut self.pending_commit_accept_idx),
            std::mem::take(&mut self.pending_kv_copy_src),
            std::mem::take(&mut self.pending_kv_copy_dst),
        )
    }

    pub(super) fn dispatch_frame(&mut self, frame: Arc<PpWireFrame>) -> Result<StageStepReply> {
        let payload = self.encode_frame_for_peers(&frame);
        for (idx, sock) in self.peer_streams.iter_mut().enumerate() {
            write_frame(sock, TAG_STEP, &payload)
                .with_context(|| format!("failed sending TAG_STEP to PP stage {}", idx + 1))?;
        }
        self.run_stage0(frame)?;
        let reply = self
            .read_final_reply()
            .context("failed reading TAG_TOKENS from final PP stage")?;
        StageStepReply::decode(&reply)
    }

    /// Runs `frame` on stage 0's local TP ranks. When stage 0 is the final stage its reply is
    /// queued exactly as a downstream final stage would have sent it.
    pub(super) fn run_stage0(&mut self, frame: Arc<PpWireFrame>) -> Result<()> {
        let mb_id = frame.micro_batch_id;
        let reply = self.stage0_pool.execute_local_step(frame)?;
        if self.peer_streams.is_empty() {
            self.local_replies.push_back(reply.encode_tagged(mb_id));
        }
        Ok(())
    }

    pub(super) fn read_final_reply(&mut self) -> Result<Vec<u8>> {
        next_final_reply(&mut self.peer_streams, &mut self.local_replies)
    }

    pub(crate) fn shutdown(&mut self) {
        if self.shutdown_sent {
            return;
        }
        self.shutdown_sent = true;
        if !self.in_flight.is_empty() {
            let _ = self.drain_in_flight();
        }
        let _ = self.drain_in_flight_prefill();
        if self.dspark_rounds > 0 {
            let avg = self.dspark_accepted_tokens as f64 / self.dspark_rounds as f64;
            info!(
                rounds = self.dspark_rounds,
                accepted_tokens = self.dspark_accepted_tokens,
                avg_accept_len = format!("{avg:.2}"),
                "DSpark5 PP speculative summary"
            );
        }
        for sock in &mut self.peer_streams {
            let _ = write_frame(sock, TAG_SHUTDOWN, &[]);
        }
        self.stage0_pool.shutdown();
    }
}

impl Drop for PpCoordinator {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod local_reply_tests {
    use super::*;

    #[test]
    fn single_stage_replies_come_back_in_submission_order() -> Result<()> {
        let first = StageStepReply::Standard {
            tokens: vec![7, 9],
            logprobs: Vec::new(),
        };
        let second = StageStepReply::Verify6Dspark {
            accepted_counts: vec![3],
            accepted_tokens: vec![1, 2, 3],
            new_drafts: vec![4, 5, 6, 7, 8],
            logprobs: Vec::new(),
        };
        let mut queue = VecDeque::new();
        queue.push_back(first.encode_tagged(3));
        queue.push_back(second.encode_tagged(4));
        let mut no_peers: Vec<TcpStream> = Vec::new();
        let (mb, got) =
            StageStepReply::decode_tagged(&next_final_reply(&mut no_peers, &mut queue)?)?;
        assert_eq!((mb, got), (3, first));
        let (mb, got) =
            StageStepReply::decode_tagged(&next_final_reply(&mut no_peers, &mut queue)?)?;
        assert_eq!((mb, got), (4, second));
        assert!(next_final_reply(&mut no_peers, &mut queue).is_err());
        Ok(())
    }
}
