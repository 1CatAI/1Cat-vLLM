// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Engine PD Disaggregation Builder, Control Dispatch & Public Accessors.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;

use anyhow::{Context, Result};
use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use onecat_plan::{
    AccelDecision, EngineConfig, ModelConfig, PdRole, SM70ExecutionPlan, SpecAccelPolicy,
};

use crate::pd_disagg::PdOrchestrator;
use crate::pd_wire::{PdControlCmd, PdPrefillTransport, PdStatusSnapshot};
use crate::pp_worker::{PpClusterGeometry, PpCoordinator};
use crate::scheduler::{
    ContinuousScheduler, DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS, PdPrefillReady,
};
use crate::tokenizer::OnecatTokenizer;

use super::OnecatEngine;
use super::pp_loop::pp_coordinator_loop;
use super::telemetry::{ResidentKvSummary, print_ready_and_kv_banner};
use super::types::{ControlCmd, EngineStats, RankInitReport, SharedState};

/// Intersects per-bucket captured speculative widths across all TP ranks (sorted ascending by
/// bucket, descending by `k`). Returns empty when MTP is inactive or no rank captured graphs.
pub(super) fn intersect_captured_spec_ks(
    reports: &[RankInitReport],
    active_mtp_steps: usize,
) -> Vec<(usize, Vec<usize>)> {
    if active_mtp_steps == 0 || reports.is_empty() {
        return Vec::new();
    }
    let Some(first) = reports.first() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for (bucket, ks0) in &first.captured_spec_ks {
        let mut common: Vec<usize> = ks0
            .iter()
            .copied()
            .filter(|&k| {
                (1..=active_mtp_steps).contains(&k)
                    && reports[1..].iter().all(|rep| {
                        rep.captured_spec_ks
                            .iter()
                            .find(|(b, _)| b == bucket)
                            .is_some_and(|(_, ks)| ks.contains(&k))
                    })
            })
            .collect();
        common.sort_unstable_by(|a, b| b.cmp(a));
        common.dedup();
        if !common.is_empty() {
            out.push((*bucket, common));
        }
    }
    out.sort_unstable_by_key(|(b, _)| *b);
    out
}

/// True when a single-stage (`pp_size == 1`) engine of a family with a PP stage path (DeepSeek-V4.1)
/// has an active DSpark5 drafter: its draft + verify rounds are implemented on that path only, so
/// it boots there with stage 0 as the final stage. PD disaggregation keeps the single-node path.
pub(super) fn single_stage_dspark(
    pp_size: usize,
    family_has_stage_path: bool,
    spec: &AccelDecision<SpecAccelPolicy>,
    pd_disaggregated: bool,
) -> bool {
    pp_size <= 1
        && family_has_stage_path
        && spec.active
        && spec.policy == SpecAccelPolicy::DSparkMarkov
        && !pd_disaggregated
}

/// Boots the multi-node Pipeline-Parallel Stage 0 engine (`pp_size > 1`), attaching optional
/// cross-cluster PD IB RDMA transport when `plan.scheduler.pd_role` is `Prefill` or `Decode`.
pub(super) fn start_pp_engine(
    config: EngineConfig,
    model_cfg: ModelConfig,
    mut plan: SM70ExecutionPlan,
    tokenizer: Arc<OnecatTokenizer>,
    eos_token_ids: Vec<i32>,
) -> Result<OnecatEngine> {
    let (
        pp_coord,
        mut startup,
        PpClusterGeometry {
            usable_kv_blocks,
            usable_gdn_slots,
            num_prefix_slots,
            captured_buckets,
            graph_max_kv_len,
            has_vision_tower,
            pd_transport,
        },
    ) = PpCoordinator::start(&config, &model_cfg, &plan)?;
    plan.reconcile_context(&config, usable_kv_blocks)?;
    startup.kv_resident = ResidentKvSummary::from_post_load(
        &plan,
        usable_kv_blocks,
        0,
        vec![usable_kv_blocks],
        usable_gdn_slots,
        num_prefix_slots,
    );
    print_ready_and_kv_banner(&startup, &config, &model_cfg, &plan);

    let shared = Arc::new(SharedState::new(EngineStats {
        ready_secs: startup.total_ready_s,
        kv_blocks_free: usable_kv_blocks,
        kv_blocks_total: usable_kv_blocks,
        mtp_steps: startup.mtp_steps,
        ..EngineStats::default()
    }));

    let scheduler = build_pp_scheduler(
        &model_cfg,
        &mut plan,
        usable_kv_blocks,
        usable_gdn_slots,
        num_prefix_slots,
        &eos_token_ids,
    );
    let pd_orchestrator = PdOrchestrator::new(
        plan.scheduler.pd_role,
        config.effective_served_name(),
        plan.pp_size,
        plan.tp_size,
        plan.dcp_size,
        plan.block_size,
        plan.max_context,
        usable_kv_blocks,
        model_cfg.vocab_size,
        eos_token_ids.clone(),
        Arc::clone(&tokenizer),
        Arc::clone(&shared),
        pd_transport,
    );

    let coord_shared = Arc::clone(&shared);
    let coord_tok = Arc::clone(&tokenizer);
    let pp_mtp_steps = startup.mtp_steps;
    let coordinator = thread::Builder::new()
        .name("onecat-pp-scheduler".to_string())
        .spawn(move || {
            pp_coordinator_loop(
                scheduler,
                coord_shared,
                coord_tok,
                pp_coord,
                captured_buckets,
                graph_max_kv_len,
                pp_mtp_steps,
            );
        })
        .context("failed to spawn PP scheduler coordinator thread")?;

    Ok(OnecatEngine {
        loras: Default::default(),
        config,
        model_cfg,
        plan,
        startup,
        tokenizer,
        eos_token_ids,
        shared,
        pd_orchestrator,
        coordinator: Some(coordinator),
        workers: Vec::new(),
        worker_txs: Vec::new(),
        has_vision_tower,
    })
}

/// Constructs the PP `ContinuousScheduler`, enforcing the critical `PdRole::Decode` prefix-cache
/// invariant: keep `UnifiedRadixCache` active for ALL prompt + generated decode blocks (99%+
/// multi-turn delta-KV skips), skip `HybridPrefixCache` (no FlashStates Unit Eviction of PD
/// blocks), and disable local prefill prefix reuse when recurrent state is present.
pub(super) fn build_pp_scheduler(
    model_cfg: &ModelConfig,
    plan: &mut SM70ExecutionPlan,
    usable_kv_blocks: usize,
    usable_gdn_slots: usize,
    num_prefix_slots: usize,
    eos_token_ids: &[i32],
) -> ContinuousScheduler {
    let pd_role = plan.scheduler.pd_role;
    let has_recurrent_prefix_state = model_cfg.has_recurrent_prefix_state(num_prefix_slots);
    let allow_prefix_reuse = if pd_role == PdRole::Decode {
        plan.enable_prefix_cache
    } else {
        plan.enable_prefix_cache
            && (model_cfg.num_gdn_layers() == 0
                || (has_recurrent_prefix_state && num_prefix_slots > 0))
    };
    plan.enable_prefix_cache = allow_prefix_reuse;

    let kv_pool = PagedKvPool::new(usable_kv_blocks, plan.block_size, allow_prefix_reuse)
        .with_dcp_size(plan.dcp_size);
    let mut scheduler = ContinuousScheduler::new(
        kv_pool,
        usable_gdn_slots,
        plan.max_concurrency,
        plan.prefill_chunk,
        plan.max_context,
        allow_prefix_reuse,
        0,
        0,
        eos_token_ids.to_vec(),
    )
    .with_vocab_size(model_cfg.vocab_size)
    .with_model_family(model_cfg.family)
    .with_pp_stages(plan.pp_size)
    .with_spec_dynamic(plan.spec_dynamic)
    .with_disable_local_prefill_prefix_reuse(
        pd_role == PdRole::Decode && has_recurrent_prefix_state,
    );

    if pd_role != PdRole::Decode
        && allow_prefix_reuse
        && has_recurrent_prefix_state
        && num_prefix_slots > 0
    {
        let policy = SparseCheckpointPolicy::sparse_default()
            .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS);
        scheduler = scheduler
            .with_hybrid_prefix_cache((usable_gdn_slots + 1) as i32, num_prefix_slots)
            .with_sparse_checkpoint_policy(policy);
    }
    scheduler.with_scheduler_policy_config(&plan.scheduler)
}

/// Processes one `ControlCmd` inside `pp_coordinator_loop`.
pub(super) fn handle_pp_control_cmd(
    cmd: ControlCmd,
    scheduler: &mut ContinuousScheduler,
    pp_coord: &mut PpCoordinator,
    tokenizer: &OnecatTokenizer,
) {
    match cmd {
        ControlCmd::Pd(pd) => match *pd {
            PdControlCmd::PeekPrefix {
                prompt_tokens,
                vision_images,
                lora_hash,
                reply_tx,
            } => {
                let matched =
                    scheduler.pd_peek_prefix_blocks(&prompt_tokens, &vision_images, lora_hash);
                let _ = reply_tx.send(matched);
            }
            PdControlCmd::EnqueuePrefill {
                xfer_id,
                req,
                ready_tx,
            } => {
                scheduler.pd_enqueue_prefill(xfer_id, req, ready_tx);
            }
            PdControlCmd::BeginHeldSend { xfer_id, reply_tx } => {
                let held = scheduler.pd_begin_held_prefill_send(xfer_id);
                let _ = reply_tx.send(held);
            }
            PdControlCmd::ReleasePrefillHold { xfer_id, reply_tx } => {
                let released = scheduler.pd_release_held_prefill(xfer_id);
                for slot in scheduler.take_released_gdn_slots() {
                    pp_coord.release_finished_slot(slot);
                }
                let _ = reply_tx.send(released);
            }
            PdControlCmd::ReserveDecode { spec, reply_tx } => {
                let out = scheduler.pd_reserve_decode(spec);
                let _ = reply_tx.send(out);
            }
            PdControlCmd::AbortDecodeReserve { seq_id, reply_tx } => {
                scheduler.pd_abort_decode_reserve(seq_id);
                for slot in scheduler.take_released_gdn_slots() {
                    pp_coord.release_finished_slot(slot);
                }
                let _ = reply_tx.send(());
            }
            PdControlCmd::ActivateDecode { spec, reply_tx } => {
                let res = scheduler.pd_activate_decode(spec, tokenizer).map(|inj| {
                    if let Some((slot, pos, first_tok, drafts)) = inj {
                        pp_coord.inject_pd_initial_drafts(slot, pos, first_tok, drafts);
                    }
                });
                let _ = reply_tx.send(res);
            }
        },
        other => super::single_node_control::fail_control_cmd(
            other,
            "control command unsupported in PP mode",
        ),
    }
}

/// Drains newly held Prefills after a PP step, attaching DSpark-5 initial drafts from `pp_coord`
/// and notifying each awaiting `/v1/internal/pd/prefill` HTTP handler.
pub(super) fn flush_newly_held_prefills(
    scheduler: &mut ContinuousScheduler,
    pp_coord: &PpCoordinator,
) {
    for held in scheduler.take_newly_held_prefills() {
        let initial_drafts = pp_coord.slot_pending_drafts(held.state_slot);
        let ready = PdPrefillReady {
            xfer_id: held.xfer_id,
            first_token: held.first_token,
            first_logprob: held.first_logprob,
            has_dspark_ctx: initial_drafts.is_some(),
            initial_drafts,
            prefill_cached_tokens: held.prefill_cached_tokens,
            total_blocks: held.total_blocks,
            block_parities: held.block_parities,
        };
        let _ = held.ready_tx.send(Ok(ready));
    }
}

impl OnecatEngine {
    #[inline]
    pub fn pd_role(&self) -> PdRole {
        self.pd_orchestrator.role()
    }

    #[inline]
    pub fn pd_orchestrator(&self) -> &Arc<PdOrchestrator> {
        &self.pd_orchestrator
    }

    pub fn pd_status(&self) -> PdStatusSnapshot {
        let held = self.shared.pd_held_prefills.load(Ordering::Acquire);
        let reserved = self.shared.pd_reserved_decodes.load(Ordering::Acquire);
        self.pd_orchestrator.status_snapshot(held, reserved)
    }

    /// Attaches an async Prefill peer transport on a `PdRole::Decode` engine.
    pub fn attach_pd_client(
        &self,
        transport: Arc<dyn PdPrefillTransport>,
        peers: Vec<String>,
        min_prompt_tokens: usize,
        runtime: tokio::runtime::Handle,
    ) -> Result<()> {
        self.pd_orchestrator
            .attach_client(transport, peers, min_prompt_tokens, runtime)
    }
}

#[cfg(test)]
mod single_stage_dspark_tests {
    use super::*;

    #[test]
    fn only_an_active_dspark_single_stage_of_a_stage_path_family_takes_it() {
        let on = AccelDecision::active(SpecAccelPolicy::DSparkMarkov, "sidecar");
        let off = AccelDecision::fallback(SpecAccelPolicy::None, "no sidecar");
        let mtp = AccelDecision::active(SpecAccelPolicy::MtpAutoregressive, "mtp");
        assert!(single_stage_dspark(1, true, &on, false));
        assert!(!single_stage_dspark(1, true, &off, false));
        assert!(!single_stage_dspark(1, true, &mtp, false));
        assert!(!single_stage_dspark(1, true, &on, true));
        // Inkling2's DSpark runs on the single-node path (its family has no stage path).
        assert!(!single_stage_dspark(1, false, &on, false));
        // PP > 1 boots the stage path already; this predicate is for one stage only.
        assert!(!single_stage_dspark(2, true, &on, false));
    }
}
