// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Engine telemetry, sleep/wake lifecycle types, worker dispatch & prompt helpers.

use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use onecat_kv::{HiCacheEvictOp, HiCachePrefetchOp, PagedKvPool, SparseCheckpointPolicy};
use onecat_models::blocks::{PoolingStrategy, step_io};
use onecat_models::{
    ModelRunner, MtpRoundInput, MtpSyncInput, PrefillLaneRunner, StepCancelGate, StepInput,
};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, GraphCache, OnecatStream, PinnedBuf,
    Session, SmPartition, Stream, stream_sync,
};
use onecat_plan::{ModelFamily, PrefillLanePlan};
use onecat_weights::LoadTimings;
use parking_lot::{Condvar, Mutex, RwLock};
use serde::{Deserialize, Serialize};

use crate::request::{GenerateRequest, SamplingParams, TokenLogprobInfo, TokenMaskProvider};
use crate::scheduler::hybrid_checkpoint::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;
use crate::scheduler::{ContinuousScheduler, PenaltyHistoryCsr};

use super::telemetry::{
    SpecGpuTimingSample, SpecRoundSample, SpecTelemetryStats, push_bounded_sample,
};

/// Sleep lifecycle state of a running `OnecatEngine`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SleepState {
    Awake,
    Sleeping { freed_vram_bytes: u64 },
}

/// JSON report returned by `OnecatEngine::sleep()` / `POST /v1/sleep`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepReport {
    pub sleeping: bool,
    pub freed_vram_mb: f64,
    pub remaining_vram_mb: f64,
}

/// JSON report returned by `OnecatEngine::wake()` / `POST /v1/wake`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WakeReport {
    pub sleeping: bool,
    pub wake_s: f64,
}

#[derive(Debug, Clone, Default)]
pub struct EngineStats {
    pub ready_secs: f64,
    pub running_reqs: usize,
    pub waiting_reqs: usize,
    pub kv_blocks_free: usize,
    pub kv_blocks_total: usize,
    pub kv_util: f64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub last_prefill_tps: f64,
    pub last_decode_tps: f64,
    pub last_queue_wait_ms: f64,
    pub avg_queue_wait_ms: f64,
    pub mtp_steps: usize,
    pub mtp_rounds: u64,
    pub spec_cost_samples_by_k: [u64; 15], // must equal scheduler MAX_K (SPEC_VERIFY_K_CEIL); tuple-assigned from policy_counts()
    pub spec_cost_overrides: u64,
    pub prefill_yields: u64,
    pub mtp_accepted_tokens: u64,
    pub avg_accept_len: f64,
    pub prefix_cache_hit_tokens: u64,
    pub prefix_cache_total_prompt_tokens: u64,
    pub prefix_cache_hits: u64,
    pub prefix_cache_lookups: u64,
    pub hicache_l2_blocks: usize,
    pub hicache_hits: u64,
    pub hicache_misses: u64,
    pub hicache_evictions: u64,
    pub hicache_prefetches: u64,
    pub prefill_lane_enabled: bool,
    pub prefill_lane_active_jobs: usize,
    pub prefill_lane_chunks_completed: u64,
    pub prefill_lane_tokens_prefilled: u64,
    /// Tokens in the currently executing Prefill Lane GPU chunk (`0` when lane is idle).
    pub prefill_lane_step_tokens: usize,
    /// `true` while rank workers (Main Path or Prefill Lane) are executing a GPU forward step.
    pub gpu_step_in_flight: bool,
    /// Total tokens in the currently active GPU forward step(s) across Main Path + Prefill Lane.
    pub gpu_step_tokens: usize,
    /// Per-tier monotonic speculative & regular-decode accounting counters (RSI-0049).
    pub spec: SpecTelemetryStats,
}

/// Computes per-rank pinned host HiCache byte budget from total node GiB and TP world size.
#[inline]
pub(super) fn hicache_per_rank_bytes(hicache_cpu_gb: f32, tp_size: usize) -> usize {
    if !hicache_cpu_gb.is_finite() || hicache_cpu_gb <= 0.0 {
        return 0;
    }
    let total_bytes = (hicache_cpu_gb as f64) * 1024.0 * 1024.0 * 1024.0;
    (total_bytes / (tp_size.max(1) as f64)) as usize
}

/// Effective per-block byte accounting shared by `L2HostHiCache` & `RankHiCacheHost`.
#[inline]
pub(super) fn hicache_effective_block_bytes(
    kv_host_bytes_per_block: usize,
    gdn_host_bytes_per_slot: usize,
) -> usize {
    if kv_host_bytes_per_block == 0 {
        return 0;
    }
    kv_host_bytes_per_block.saturating_add(gdn_host_bytes_per_slot / 16)
}

#[derive(Clone)]
pub(super) struct SchedulerRebuildConfig {
    pub(super) block_size: usize,
    pub(super) max_concurrency: usize,
    pub(super) prefill_chunk: usize,
    pub(super) max_context: usize,
    pub(super) vocab_size: usize,
    pub(super) hidden_size: usize,
    pub(super) allow_prefix_reuse_base: bool,
    pub(super) has_gdn: bool,
    pub(super) model_family: ModelFamily,
    pub(super) hicache_cpu_gb: f32,
    pub(super) spec_dynamic: bool,
    pub(super) uses_ngram_drafter: bool,
    pub(super) tp_size: usize,
    pub(super) dcp_size: usize,
    pub(super) eos_token_ids: Vec<i32>,
    pub(super) prefill_lane: Option<PrefillLanePlan>,
}

impl SchedulerRebuildConfig {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        &self,
        usable_kv_blocks: usize,
        usable_gdn_slots: usize,
        num_gdn_prefix_slots: usize,
        gdn_prefix_slot_start: i32,
        active_mtp_steps: usize,
        active_mtp_max_batch: usize,
        kv_host_bytes_per_block: usize,
        gdn_host_bytes_per_slot: usize,
    ) -> ContinuousScheduler {
        let allow_prefix_reuse =
            self.allow_prefix_reuse_base && (!self.has_gdn || num_gdn_prefix_slots > 0);
        let kv_pool = PagedKvPool::new(usable_kv_blocks, self.block_size, allow_prefix_reuse)
            .with_dcp_size(self.dcp_size);
        let mut scheduler = ContinuousScheduler::new(
            kv_pool,
            usable_gdn_slots,
            self.max_concurrency,
            self.prefill_chunk,
            self.max_context,
            allow_prefix_reuse,
            active_mtp_steps,
            active_mtp_max_batch,
            self.eos_token_ids.clone(),
        )
        .with_vocab_size(self.vocab_size)
        .with_model_family(self.model_family)
        .with_spec_dynamic(self.spec_dynamic)
        .with_ngram_prefix_seed(self.uses_ngram_drafter && active_mtp_steps > 0);
        if allow_prefix_reuse && self.has_gdn && num_gdn_prefix_slots > 0 {
            let policy = SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS);
            scheduler = scheduler
                .with_hybrid_prefix_cache(gdn_prefix_slot_start, num_gdn_prefix_slots)
                .with_sparse_checkpoint_policy(policy);
        }
        let per_rank_bytes = hicache_per_rank_bytes(self.hicache_cpu_gb, self.tp_size);
        let eff_bpb =
            hicache_effective_block_bytes(kv_host_bytes_per_block, gdn_host_bytes_per_slot);
        let supports_hicache = !self.has_gdn || gdn_host_bytes_per_slot > 0;
        if allow_prefix_reuse
            && supports_hicache
            && per_rank_bytes > 0
            && eff_bpb > 0
            && per_rank_bytes >= eff_bpb
        {
            scheduler.enable_hicache(per_rank_bytes, eff_bpb);
        }
        if let Some(ref lane_plan) = self.prefill_lane {
            scheduler = scheduler.with_prefill_lane(lane_plan.clone());
        }
        scheduler
    }
}

/// Lookahead metadata enabling GPU-resident Step `N+1` CUDA Graph chaining (`OverlapScheduler v2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct LookaheadPlan {
    pub(super) bucket: usize,
}

pub(super) struct StepDispatch {
    pub(super) input: StepInput,
    pub(super) graph_bucket: Option<usize>,
    pub(super) lookahead: Option<LookaheadPlan>,
    pub(super) sampling: Vec<SamplingParams>,
    pub(super) penalty_csr: Option<Arc<PenaltyHistoryCsr>>,
    pub(super) all_pure_greedy: bool,
    pub(super) seeds: Vec<u64>,
    pub(super) restore_gdn_copies: Vec<(i32, i32)>,
    pub(super) save_gdn_copies: Vec<(i32, i32)>,
    pub(super) released_gdn_slots: Vec<i32>,
    pub(super) hicache_evict_ops: Vec<HiCacheEvictOp>,
    pub(super) hicache_prefetch_ops: Vec<HiCachePrefetchOp>,
    pub(super) ngram_prefix_seeds: Vec<(i32, Vec<i32>)>,
    pub(super) token_masks: Vec<Option<(Arc<dyn TokenMaskProvider>, String)>>,
    pub(super) use_restricted_stream: bool,
    pub(super) cancel_gate: Option<Arc<StepCancelGate>>,
}

pub(super) type BtRecyclePool = Arc<Mutex<Vec<Vec<i32>>>>;

pub(super) struct MtpRoundDispatch {
    pub(super) round: MtpRoundInput,
    pub(super) bucket: Option<usize>,
    pub(super) sampling: Vec<SamplingParams>,
    pub(super) penalty_csr: Option<Arc<PenaltyHistoryCsr>>,
    pub(super) token_masks: Vec<Option<(Arc<dyn TokenMaskProvider>, String)>>,
    pub(super) all_pure_greedy: bool,
    pub(super) seeds: Vec<u64>,
    pub(super) released_gdn_slots: Vec<i32>,
    pub(super) hicache_evict_ops: Vec<HiCacheEvictOp>,
    pub(super) hicache_prefetch_ops: Vec<HiCachePrefetchOp>,
    pub(super) use_restricted_stream: bool,
    pub(super) record_gpu_timing: bool,
    pub(super) prev_sync: Option<Arc<MtpSyncInput>>,
    pub(super) bt_recycle: Option<BtRecyclePool>,
}

pub(super) type CreateLaneReplyTx =
    std_mpsc::Sender<(Session, Result<Option<Box<dyn PrefillLaneRunner>>>)>;

pub(super) enum WorkerCmd {
    Adapter(super::lora::Update),
    CreatePrefillLane {
        lane_sess: Session,
        max_chunk_tokens: usize,
        reply_tx: CreateLaneReplyTx,
    },
    SetMainRestrictedPartition(Option<SmPartition>),
    /// Explicitly syncs every rank's whole-GPU `primary` stream before Mini-PD transitions into
    /// `Restricted`/`Full` lane execution so overlapped GPU work never violates SM disjointness.
    DrainPrimary,
    Step(Arc<StepDispatch>),
    /// Consumes the in-flight lookahead Step `N+1`, optionally chaining Step `N+2` before sync.
    ContinueLookahead {
        next_lookahead: Option<LookaheadPlan>,
        batch_size: i32,
    },
    MtpRound(Arc<MtpRoundDispatch>),
    MtpSync {
        input: Arc<MtpSyncInput>,
        use_restricted_stream: bool,
    },
    EmbedChunk {
        step: Arc<StepInput>,
        hicache_evict_ops: Vec<HiCacheEvictOp>,
    },
    Sleep,
    Wake,
    Shutdown,
}

pub(super) enum WorkerResult {
    Tokens {
        tokens: Vec<i32>,
        logprobs: Option<Vec<Option<TokenLogprobInfo>>>,
        lookahead_launched: bool,
    },
    /// All sequences in the dispatched prefill step were cancelled and aborted mid-layer cleanly.
    Aborted,
    MtpRound {
        drafts: Vec<i32>,
        verify: Vec<i32>,
        accepted_counts: Option<Vec<i32>>,
        logprobs: Option<Vec<Option<TokenLogprobInfo>>>,
        gpu_timing: Option<onecat_models::SpecGpuTiming>,
        sync_launched_in_round: bool,
    },
    EmbedHidden(Option<Vec<f32>>),
    Synced,
    Slept {
        freed_vram_bytes: u64,
        remaining_vram_bytes: u64,
    },
    Woken(Box<RankInitReport>),
}

/// Per-rank async D2H stream, hardware events & ping-pong token ring for `OverlapScheduler v2`.
pub(super) struct OverlapRankState {
    pub(super) d2h_stream: Stream,
    pub(super) step_done_event: Event,
    pub(super) d2h_done_events: [Event; 2],
    pub(super) cancel_events: [Event; 2],
    pub(super) d_out_ring: [DeviceBuffer; 2],
    pub(super) h_out_ring: [PinnedBuf<i32>; 2],
    pub(super) active_slot: usize,
    pub(super) in_flight_slot: Option<usize>,
    pub(super) in_flight_batch: i32,
}

impl OverlapRankState {
    pub(super) fn alloc(sess: &Session, max_batch: usize, stream: OnecatStream) -> Result<Self> {
        let cap = max_batch.max(1);
        Ok(Self {
            d2h_stream: Stream::new(sess, false)?,
            step_done_event: Event::new(sess, false)?,
            d2h_done_events: [Event::new(sess, false)?, Event::new(sess, false)?],
            cancel_events: [Event::new(sess, false)?, Event::new(sess, false)?],
            d_out_ring: [
                sess.alloc_zeroed(cap * 4, stream)?,
                sess.alloc_zeroed(cap * 4, stream)?,
            ],
            h_out_ring: [PinnedBuf::zeroed(cap)?, PinnedBuf::zeroed(cap)?],
            active_slot: 0,
            in_flight_slot: None,
            in_flight_batch: 0,
        })
    }

    pub(super) fn kick_async_d2h(
        &mut self,
        slot: usize,
        b: usize,
        rank: usize,
        compute_stream: OnecatStream,
    ) -> Result<()> {
        if rank != 0 || b == 0 {
            return Ok(());
        }
        ops_mem::event_record(&self.step_done_event, compute_stream)?;
        ops_mem::stream_wait_event(self.d2h_stream.raw(), &self.step_done_event)?;
        ops_mem::memcpy_d2h_slice_async(
            &mut self.h_out_ring[slot][..b],
            DevicePtr::from_buf(&self.d_out_ring[slot]),
            self.d2h_stream.raw(),
        )?;
        ops_mem::event_record(&self.d2h_done_events[slot], self.d2h_stream.raw())
    }

    pub(super) fn wait_and_read(&self, slot: usize, b: usize, rank: usize) -> Result<Vec<i32>> {
        if rank != 0 {
            return Ok(Vec::new());
        }
        if b > 0 {
            self.d2h_done_events[slot].sync()?;
        }
        Ok(self.h_out_ring[slot][..b].to_vec())
    }

    pub(super) fn drain_streams(&mut self, compute_stream: OnecatStream) -> Result<()> {
        self.in_flight_slot = None;
        self.in_flight_batch = 0;
        stream_sync(compute_stream)?;
        self.d2h_stream.sync()?;
        Ok(())
    }

    pub(super) fn can_lookahead(
        family: ModelFamily,
        graph_cache: &GraphCache,
        captured_decode_buckets: &HashSet<usize>,
        plan: Option<LookaheadPlan>,
    ) -> Option<LookaheadPlan> {
        plan.filter(|la| {
            family.supports_decode_lookahead()
                && captured_decode_buckets.contains(&la.bucket)
                && graph_cache.has(la.bucket as u64)
                && step_io::has_active_decode_ring()
        })
    }

    pub(super) fn broadcast_if_replicated(
        world_size: usize,
        comm: Option<&Comm>,
        runner: &dyn ModelRunner,
        buf: &DeviceBuffer,
        b: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if !runner.lm_head_is_sharded() && world_size > 1 {
            let c = comm.ok_or_else(|| anyhow::anyhow!("TP > 1 requires Comm"))?;
            ops_comm::broadcast(c, DeviceMutPtr::from_buf(buf), (b as usize) * 4, 0, stream)?;
        }
        Ok(())
    }

    pub(super) fn launch_lookahead(
        &mut self,
        meta: (usize, usize, i32, LookaheadPlan),
        comm: Option<&Comm>,
        runner: &mut dyn ModelRunner,
        graph_cache: &GraphCache,
        slots: (usize, usize),
        stream: OnecatStream,
    ) -> Result<()> {
        let (rank, world_size, b, la) = meta;
        let (prev_slot, next_slot) = slots;
        let prev_ptr = DevicePtr::from_buf(&self.d_out_ring[prev_slot]);
        if !step_io::advance_active_decode_ring(prev_ptr, b, stream)? {
            bail!("active decode ring unavailable during lookahead");
        }
        graph_cache.launch(la.bucket as u64, stream)?;
        let dst = self.d_out_ring[next_slot].as_mut_ptr() as *mut i32;
        runner.greedy_argmax_prepared(comm, b, dst, stream)?;
        let out_buf = &self.d_out_ring[next_slot];
        Self::broadcast_if_replicated(world_size, comm, runner, out_buf, b, stream)?;
        self.kick_async_d2h(next_slot, b as usize, rank, stream)?;
        self.in_flight_slot = Some(next_slot);
        self.in_flight_batch = b;
        self.active_slot = next_slot;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn continue_lookahead(
        &mut self,
        meta: (usize, usize, ModelFamily, i32),
        comm: Option<&Comm>,
        runner: &mut dyn ModelRunner,
        graph_cache: &GraphCache,
        captured_decode_buckets: &HashSet<usize>,
        next_lookahead: Option<LookaheadPlan>,
        stream: OnecatStream,
    ) -> Result<WorkerResult> {
        let (rank, world_size, family, batch_size) = meta;
        let cur_slot = self
            .in_flight_slot
            .take()
            .ok_or_else(|| anyhow::anyhow!("ContinueLookahead without in-flight slot"))?;
        let cur_b = self.in_flight_batch.max(batch_size);
        if let Some(la) =
            Self::can_lookahead(family, graph_cache, captured_decode_buckets, next_lookahead)
        {
            let (m, slots) = ((rank, world_size, cur_b, la), (cur_slot, cur_slot ^ 1));
            self.launch_lookahead(m, comm, runner, graph_cache, slots, stream)?;
            let tokens = self.wait_and_read(cur_slot, cur_b as usize, rank)?;
            return Ok(WorkerResult::Tokens {
                tokens,
                logprobs: None,
                lookahead_launched: true,
            });
        }
        let tokens = self.wait_and_read(cur_slot, cur_b as usize, rank)?;
        self.drain_streams(stream)?;
        Ok(WorkerResult::Tokens {
            tokens,
            logprobs: None,
            lookahead_launched: false,
        })
    }
}

impl Drop for OverlapRankState {
    fn drop(&mut self) {
        let _ = self.d2h_stream.sync();
    }
}

pub(super) type EmbedReplyTx = std_mpsc::Sender<Result<Vec<(Vec<f32>, usize)>>>;

pub(super) enum ControlCmd {
    Sleep {
        drain_timeout: Duration,
        reply_tx: std_mpsc::Sender<Result<SleepReport>>,
    },
    Wake {
        reply_tx: std_mpsc::Sender<Result<WakeReport>>,
    },
    Embed {
        token_seqs: Vec<Vec<i32>>,
        pooling: PoolingStrategy,
        dimensions: Option<usize>,
        reply_tx: EmbedReplyTx,
    },
}

pub(super) struct RankInitReport {
    pub(super) accel: Option<onecat_plan::AccelerationProfile>,
    pub(super) rank: usize,
    pub(super) timings: LoadTimings,
    pub(super) graph_s: f64,
    pub(super) captured_buckets: Vec<usize>,
    pub(super) lazy_buckets: Vec<usize>,
    pub(super) mtp_steps: usize,
    pub(super) mtp_max_batch: usize,
    pub(super) mtp_captured_buckets: Vec<usize>,
    pub(super) mtp_lazy_buckets: Vec<usize>,
    pub(super) captured_spec_ks: Vec<(usize, Vec<usize>)>,
    pub(super) usable_kv_blocks: usize,
    pub(super) usable_gdn_slots: usize,
    pub(super) num_gdn_prefix_slots: usize,
    pub(super) gdn_prefix_slot_start: i32,
    pub(super) graph_max_kv_len: i32,
    pub(super) kv_host_bytes_per_block: usize,
    pub(super) gdn_host_bytes_per_slot: usize,
    pub(super) supports_embeddings: bool,
    pub(super) accepts_external_drafts: bool,
}

/// Intersects per-bucket captured speculative widths across all TP ranks (sorted ascending by
/// bucket, descending by `k`; up to the Stage 2 wide-suffix ceiling). Empty without MTP graphs.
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
                (1..=active_mtp_steps.max(onecat_plan::SPEC_VERIFY_K_CEIL)).contains(&k)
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

pub(crate) struct SharedState {
    pub(super) incoming: Mutex<Vec<GenerateRequest>>,
    pub(super) has_incoming: AtomicBool,
    pub(super) incoming_reqs: AtomicUsize,
    pub(super) gpu_step_tokens: AtomicUsize,
    pub(super) lane_step_tokens: AtomicUsize,
    pub(super) wake: Condvar,
    pub(super) shutdown: AtomicBool,
    pub(super) coordinator_exited: AtomicBool,
    pub(super) sleeping: AtomicBool,
    pub(super) sleep_state: RwLock<SleepState>,
    pub(super) last_remaining_vram_bytes: AtomicU64,
    pub(super) control_cmd: Mutex<VecDeque<ControlCmd>>,
    pub(super) has_control: AtomicBool,
    pub(super) lifecycle_lock: Mutex<()>,
    pub(super) next_req_id: AtomicU64,
    pub(super) stats: RwLock<EngineStats>,
    pub(super) spec_gpu_timing_enabled: AtomicBool,
    pub(super) spec_gpu_samples: Mutex<Vec<SpecGpuTimingSample>>,
    pub(super) spec_round_samples: Mutex<Vec<SpecRoundSample>>,
    pub(super) suffix: super::suffix_control::SuffixSwitch,
    /// Live RadixCache block-hash digest snapshot shared across runtime & serving layers.
    #[allow(dead_code)]
    pub radix_digest_hashes: Arc<RwLock<Vec<u64>>>,
}

/// Alias for `SharedState` exposed for cross-track live radix digest inspection.
#[allow(dead_code)]
pub(crate) type EngineShared = SharedState;

impl SharedState {
    pub(super) fn new(stats: EngineStats) -> Self {
        Self {
            incoming: Mutex::new(Vec::new()),
            has_incoming: AtomicBool::new(false),
            incoming_reqs: AtomicUsize::new(0),
            gpu_step_tokens: AtomicUsize::new(0),
            lane_step_tokens: AtomicUsize::new(0),
            wake: Condvar::new(),
            shutdown: AtomicBool::new(false),
            coordinator_exited: AtomicBool::new(false),
            sleeping: AtomicBool::new(false),
            sleep_state: RwLock::new(SleepState::Awake),
            last_remaining_vram_bytes: AtomicU64::new(0),
            control_cmd: Mutex::new(VecDeque::new()),
            has_control: AtomicBool::new(false),
            lifecycle_lock: Mutex::new(()),
            next_req_id: AtomicU64::new(1),
            stats: RwLock::new(stats),
            spec_gpu_timing_enabled: AtomicBool::new(false),
            spec_gpu_samples: Mutex::new(Vec::new()),
            spec_round_samples: Mutex::new(Vec::new()),
            suffix: Default::default(),
            radix_digest_hashes: Arc::new(RwLock::new(Vec::new())),
        }
    }

    pub(super) fn push_spec_gpu_sample(&self, sample: SpecGpuTimingSample) {
        push_bounded_sample(&mut self.spec_gpu_samples.lock(), sample);
    }

    pub(super) fn push_spec_round_sample(&self, sample: SpecRoundSample) {
        push_bounded_sample(&mut self.spec_round_samples.lock(), sample);
    }

    pub(crate) fn snapshot_stats(&self) -> EngineStats {
        let mut st = self.stats.read().clone();
        let inc = self.incoming_reqs.load(Ordering::Acquire);
        st.waiting_reqs = st.waiting_reqs.saturating_add(inc);
        let lane_toks = self.lane_step_tokens.load(Ordering::Acquire);
        let gpu_toks = self
            .gpu_step_tokens
            .load(Ordering::Acquire)
            .saturating_add(lane_toks);
        st.prefill_lane_step_tokens = lane_toks;
        st.gpu_step_tokens = gpu_toks;
        st.gpu_step_in_flight = gpu_toks > 0;
        st
    }

    pub(super) fn push_control_cmd(&self, cmd: ControlCmd) -> Result<()> {
        {
            let mut q = self.control_cmd.lock();
            if self.coordinator_exited.load(Ordering::Acquire) {
                bail!("engine shut down");
            }
            q.push_back(cmd);
            self.has_control.store(true, Ordering::Release);
        }
        {
            let _inc = self.incoming.lock();
            self.wake.notify_all();
        }
        Ok(())
    }
}

pub(super) struct LoopMetrics {
    pub(super) total_prompt_tokens: u64,
    pub(super) total_completion_tokens: u64,
    pub(super) total_mtp_rounds: u64,
    pub(super) total_mtp_accepted: u64,
    pub(super) spec: SpecTelemetryStats,
    pub(super) last_prefill_tps: f64,
    pub(super) last_decode_tps: f64,
    pub(super) last_published_running: usize,
    pub(super) last_digest_key: (usize, usize, u64, u64),
    pub(super) dirty: bool,
    pub(super) last_publish: Instant,
}

impl LoopMetrics {
    pub(super) fn new() -> Self {
        Self {
            total_prompt_tokens: 0,
            total_completion_tokens: 0,
            total_mtp_rounds: 0,
            total_mtp_accepted: 0,
            spec: SpecTelemetryStats::default(),
            last_prefill_tps: 0.0,
            last_decode_tps: 0.0,
            last_published_running: 0,
            last_digest_key: (usize::MAX, usize::MAX, u64::MAX, u64::MAX),
            dirty: false,
            last_publish: Instant::now(),
        }
    }

    pub(super) fn publish(
        &mut self,
        shared: &Arc<SharedState>,
        scheduler: &ContinuousScheduler,
        mtp_steps: usize,
    ) {
        let digest_key = (
            scheduler.l1_cached_blocks(),
            scheduler.l2_cached_blocks(),
            scheduler.prefix_cache_hits(),
            scheduler.prefix_cache_lookups(),
        );
        let refresh_digest = digest_key != self.last_digest_key;
        update_stats(
            shared,
            scheduler,
            self.total_prompt_tokens,
            self.total_completion_tokens,
            self.last_prefill_tps,
            self.last_decode_tps,
            mtp_steps,
            self.total_mtp_rounds,
            self.total_mtp_accepted,
            &self.spec,
            refresh_digest,
        );
        if refresh_digest {
            self.last_digest_key = digest_key;
        }
        self.last_published_running = scheduler
            .running_count()
            .saturating_add(scheduler.lane_active_jobs());
        self.dirty = false;
        self.last_publish = Instant::now();
    }
}

pub(super) use super::submit::{drain_incoming_fast, reject_incoming_fast};

#[inline]
pub(super) fn take_control_cmd(shared: &SharedState) -> Option<ControlCmd> {
    if shared.has_control.load(Ordering::Acquire) {
        let mut ctrl = shared.control_cmd.lock();
        let next = ctrl.pop_front();
        if ctrl.is_empty() {
            shared.has_control.store(false, Ordering::Release);
        }
        next
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn update_stats(
    shared: &Arc<SharedState>,
    scheduler: &ContinuousScheduler,
    total_prompt_tokens: u64,
    total_completion_tokens: u64,
    last_prefill_tps: f64,
    last_decode_tps: f64,
    mtp_steps: usize,
    total_mtp_rounds: u64,
    total_mtp_accepted: u64,
    spec: &SpecTelemetryStats,
    refresh_digest: bool,
) {
    let (lane_active, lane_chunks, lane_tokens, _) = scheduler.lane_metrics();
    let main_toks = shared.gpu_step_tokens.load(Ordering::Acquire);
    let lane_toks = shared.lane_step_tokens.load(Ordering::Acquire);
    let gpu_toks = main_toks.saturating_add(lane_toks);
    let mut st = shared.stats.write();
    st.running_reqs = scheduler.running_count().saturating_add(lane_active);
    st.waiting_reqs = scheduler.waiting_count();
    st.kv_blocks_free = scheduler.kv_blocks_free();
    st.kv_blocks_total = scheduler.kv_blocks_total();
    st.kv_util = scheduler.kv_utilization();
    st.total_prompt_tokens = total_prompt_tokens;
    st.total_completion_tokens = total_completion_tokens;
    st.last_prefill_tps = last_prefill_tps;
    st.last_decode_tps = last_decode_tps;
    st.last_queue_wait_ms = scheduler.last_queue_wait_ms();
    st.avg_queue_wait_ms = scheduler.avg_queue_wait_ms();
    st.mtp_steps = mtp_steps;
    st.mtp_rounds = total_mtp_rounds;
    (
        st.spec_cost_samples_by_k,
        st.spec_cost_overrides,
        st.prefill_yields,
    ) = scheduler.policy_counts();
    st.mtp_accepted_tokens = total_mtp_accepted;
    st.avg_accept_len = if total_mtp_rounds > 0 {
        total_mtp_accepted as f64 / total_mtp_rounds as f64
    } else {
        0.0
    };
    st.spec = spec.clone();
    st.prefix_cache_hit_tokens = scheduler.prefix_cache_hit_tokens();
    st.prefix_cache_total_prompt_tokens = scheduler.prefix_cache_total_prompt_tokens();
    st.prefix_cache_hits = scheduler.prefix_cache_hits();
    st.prefix_cache_lookups = scheduler.prefix_cache_lookups();
    let hm = scheduler.hicache_metrics();
    st.hicache_l2_blocks = hm.l2_blocks_stored;
    st.hicache_hits = hm.l2_prefetch_hits;
    st.hicache_misses = hm.l2_prefetch_misses;
    st.hicache_evictions = hm.l2_evict_writes;
    st.hicache_prefetches = hm.l2_prefetch_hits;
    st.prefill_lane_enabled = scheduler.prefill_lane_enabled();
    st.prefill_lane_active_jobs = lane_active;
    st.prefill_lane_chunks_completed = lane_chunks;
    st.prefill_lane_tokens_prefilled = lane_tokens;
    st.prefill_lane_step_tokens = lane_toks;
    st.gpu_step_tokens = gpu_toks;
    st.gpu_step_in_flight = gpu_toks > 0;
    drop(st);
    if refresh_digest {
        *shared.radix_digest_hashes.write() = scheduler.radix_digest(64);
    }
}
