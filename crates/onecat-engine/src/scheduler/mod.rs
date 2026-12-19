// SPDX-License-Identifier: Apache-2.0
// onecat-loc-exempt: Cohesive ContinuousScheduler core state machine, request admission, and cancellation lifecycle
// 1Cat-vLLM 2.0.0 — Continuous Batching Scheduler with Pure Prefill/Decode Separation,
// SGLang LPM/FCFS Admission, AdmissionWatermark, UnifiedRadixCache Checkpoints & MTP k=1..7.

mod adaptive_spec;
mod batch;
mod commit;
mod detokenizer;
mod lane;
mod loop_guard;
mod pd_handoff;
mod policy;
pub(crate) mod prefix;
mod spec_cost;
mod vision_prefix;

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Result, bail};
use onecat_kv::{
    HiCacheEvictOp, HiCacheMetrics, HiCachePrefetchOp, HybridCheckpointLevel, HybridPrefixCache,
    PagedKvPool, RadixEvictionPolicy,
};
use onecat_models::{MtpRoundInput, StepInput};
use onecat_plan::{
    HybridCheckpointLevelKind, ModelFamily, RadixEvictionPolicyKind, SchedulerPolicyConfig,
};
use tracing::warn;

use crate::request::{
    CancellationToken, FinishReason, GenerateRequest, SamplingParams, TokenMaskProvider,
    TokenOutput,
};

pub use self::adaptive_spec::AdaptiveSpecController;
use self::detokenizer::SeqDetokState;
pub use self::detokenizer::{DeferredToken, decode_token_with_raw_bytes};
pub use self::lane::LaneChunkTask;
pub use self::pd_handoff::{
    PdActivateDecodeSpec, PdDecodeReservation, PdDecodeReserveSpec, PdNewlyHeld, PdPrefillReady,
    PdReserveOutcome,
};
pub use self::policy::{
    AdmissionWatermark, SchedulePolicy, SchedulerMetricsSnapshot, SchedulerPhase,
};
pub(crate) use self::prefix::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;

/// `(temp_seq_id, gdn_slot, kv_slots, block_table, hicache_evicts)` for an isolated embed step.
pub type TempEmbedAlloc = (u64, i32, Vec<i32>, Vec<i32>, Vec<HiCacheEvictOp>);

const DEFAULT_LPM_MAX_WAIT_STEPS: u64 = 6;
pub(super) const SJF_SHORT_PROMPT_TOKENS: usize = 256;
pub(super) const SJF_FAST_LANE_WAIT_STEPS: u64 = 2;
/// Maximum cached prefix history window seeded into model-free N-gram lookup drafters
/// (matches `NgramLookupDrafter::max_history_tokens`).
pub(crate) const NGRAM_PREFIX_SEED_WINDOW: usize = 16_384;

pub(super) struct WaitingRequest {
    pub(super) req: GenerateRequest,
    pub(super) enqueued_at_cycle: u64,
    /// First-enqueue arrival cycle, preserved across preempt / Prefill-Lane requeues; the
    /// `--schedule-policy priority` tie-break key is `(priority, arrival_cycle)`.
    pub(super) arrival_cycle: u64,
    pub(super) enqueued_at: Instant,
    pub(super) wait_steps: u64,
    pub(super) bypassed_by_long: bool,
    /// Preserves already-generated tokens across KV OOM preemption so `max_tokens` stays exact.
    pub(super) preempted_generated_tokens: Vec<i32>,
}

/// Pre-packed CSR unique-token history built ONCE on the coordinator for GPU penalties
/// (`count == 0` => prompt-only `repetition_penalty`, `count > 0` => output count).
#[derive(Debug, Clone, Default)]
pub struct PenaltyHistoryCsr {
    pub offsets: Vec<i32>,
    pub ids: Vec<i32>,
    pub counts: Vec<i32>,
}

pub(super) struct ActiveSequence {
    pub(super) req: GenerateRequest,
    pub(super) gdn_slot: i32,
    pub(super) mtp_slot: i32,
    pub(super) needs_gdn_reset: bool,
    /// True for one Decode step after disaggregated PD handoff so `SharedEngramHost` seeds
    /// `[prompt[pos-3], prompt[pos-2], prompt[pos-1]]` before Round-1 Engram lookup.
    pub(super) needs_engram_seed: bool,
    /// True for one Decode step after disaggregated PD handoff when penalties/logit_bias are
    /// active so Stage 3 seeds `SlotPenaltyHistory` with prompt + first_token counts.
    pub(super) needs_penalty_seed: bool,
    /// True when a model-free N-gram drafter must reset & seed `mtp_slot` from cached prompt
    /// history before its first uncached prefill chunk (`start > 0`).
    pub(super) needs_ngram_prefix_seed: bool,
    /// `(src_prefix_gdn_slot, pinned_block_hash)` to restore via D2D before first prefill chunk.
    pub(super) pending_gdn_restore: Option<(i32, u64)>,
    /// Parent checkpoint block hash restored at admission (persists past first prefill chunk so
    /// committing the new terminal Endpoint can demote obsolete linear-parent turns).
    pub(super) restored_prefix_hash: Option<u64>,
    /// Sorted token offsets (shared-prefix RadixTree splits + replay + periodic) for sparse GDN save.
    pub(super) checkpoint_targets: Vec<usize>,
    /// Subset of `checkpoint_targets` that are interior periodic checkpoints (`CheckpointTier::Periodic`).
    pub(super) periodic_checkpoints: Vec<usize>,
    /// Subset of `checkpoint_targets` that are shared-prefix fork boundaries (`is_fork = true`).
    pub(super) split_checkpoints: Vec<usize>,
    pub(super) prompt_processed: usize,
    pub(super) initial_uncached_tokens: usize,
    pub(super) admitted_at: Instant,
    /// First-enqueue arrival cycle carried through waiting -> running -> lane transitions;
    /// stable tie-break key for `--schedule-policy priority` ordering.
    pub(super) arrival_cycle: u64,
    /// Timestamp of the most recent emitted output token for per-sequence Decode ITL measurement.
    pub(super) last_token_at: Option<Instant>,
    /// True logical KV length committed for this sequence (may be <= kv_pool.seq_len after MTP lookahead).
    pub(super) kv_len: usize,
    /// True iff MTP KV cache is strictly synchronized at `kv_len` and `(m_{kv_len-1}, draft_0)` is valid.
    pub(super) mtp_ready: bool,
    pub(super) generated_tokens: Vec<i32>,
    pub(super) all_tokens: Vec<i32>,
    /// Incrementally maintained unique token counts (`0` = prompt-only, `>0` = generated count),
    /// populated ONLY when `req.sampling.has_penalties_or_bias()` is true (O(1) update per token).
    pub(super) penalty_counts: HashMap<i32, i32>,
    /// Most recent sampled token's optional logprob metadata (used by PD Prefill handoff).
    pub(super) last_logprob: Option<crate::request::TokenLogprobInfo>,
}

impl ActiveSequence {
    pub(super) fn is_prefilling(&self) -> bool {
        self.prompt_processed < self.req.prompt_tokens.len()
    }
}

pub struct ScheduledSeqMeta {
    pub seq_id: u64,
    pub seed: u64,
    pub lora_slot: i32,
    pub chunk_tokens: usize,
    pub produces_output: bool,
    pub sampling: SamplingParams,
    pub token_mask: Option<Arc<dyn TokenMaskProvider>>,
    pub generated_prefix: String,
    /// Non-empty (`len >= 2`) for Jump-Forward deterministic multi-token ingest steps.
    pub jump_forward_tokens: Vec<i32>,
    /// Shared lock-free cancellation handle for cooperative inter-layer prefill abort.
    pub cancel: CancellationToken,
    /// True on the very first Decode step after disaggregated PD import when penalties are active.
    pub needs_penalty_seed: bool,
}

pub struct ScheduledStep {
    pub input: StepInput,
    pub seqs: Vec<ScheduledSeqMeta>,
    pub penalty_csr: Option<Arc<PenaltyHistoryCsr>>,
    /// `(src_prefix_gdn_slot, dst_active_gdn_slot)` async D2D copies run BEFORE forward.
    pub restore_gdn_copies: Vec<(i32, i32)>,
    /// `(src_active_gdn_slot, dst_prefix_gdn_slot)` async D2D copies run AFTER forward.
    pub save_gdn_copies: Vec<(i32, i32)>,
    /// Logical GDN slots released by finished/cancelled/preempted sequences since the previous step.
    pub released_gdn_slots: Vec<i32>,
    /// L1 -> L2 HiCache DMA eviction ops queued while allocating KV blocks for this step.
    pub hicache_evict_ops: Vec<HiCacheEvictOp>,
    /// L2 -> L1 HiCache DMA prefetch ops to restore warm CPU-cached KV/GDN blocks before forward.
    pub hicache_prefetch_ops: Vec<HiCachePrefetchOp>,
    pub(super) pinned_restore_hashes: Vec<u64>,
    /// `(seq_id, token_count, dst_prefix_slot, boundary_hash, tier)`
    pub(crate) pending_gdn_saves: Vec<(u64, usize, i32, u64, onecat_kv::CheckpointTier)>,
    /// Optional `(mtp_slot, cached_prefix_tokens)` seeds for model-free N-gram lookup drafters
    /// when a sequence begins prefill after a prefix-cache hit (`positions[0] > 0`).
    pub ngram_prefix_seeds: Vec<(i32, Vec<i32>)>,
}

pub(super) fn adapter_ids(seqs: &[ScheduledSeqMeta]) -> Vec<i32> {
    if seqs.iter().any(|s| s.lora_slot >= 0) {
        seqs.iter().map(|s| s.lora_slot).collect()
    } else {
        Vec::new()
    }
}

impl ScheduledStep {
    /// Returns `true` when any output-producing sequence in this step requires synchronous
    /// detokenization before scheduling the next step (`stop_strings`, `token_mask`, or Jump-Forward).
    #[inline]
    pub fn needs_sync_detok(&self) -> bool {
        self.seqs.iter().any(|s| {
            !s.jump_forward_tokens.is_empty()
                || (s.produces_output
                    && (s.token_mask.is_some() || !s.sampling.stop_strings.is_empty()))
        })
    }
}

pub struct ScheduledMtpRound {
    pub round: MtpRoundInput,
    pub seq_ids: Vec<u64>,
    pub old_gdn_slots: Vec<i32>,
    pub has_stop_strings: bool,
    pub sampling: Vec<SamplingParams>,
    pub penalty_csr: Option<Arc<PenaltyHistoryCsr>>,
    /// Per-sequence `(provider, decoded_prefix)` for grammar-guided speculative verify bitmasks
    /// (empty when no sequence in the round is grammar-constrained).
    pub token_masks: Vec<Option<(Arc<dyn TokenMaskProvider>, String)>>,
    pub seeds: Vec<u64>,
    pub all_pure_greedy: bool,
    /// Logical GDN slots released by finished/cancelled/preempted sequences since the previous step.
    pub released_gdn_slots: Vec<i32>,
    /// L1 -> L2 HiCache DMA eviction ops queued while allocating MTP verify KV blocks.
    pub hicache_evict_ops: Vec<HiCacheEvictOp>,
    /// L2 -> L1 HiCache DMA prefetch ops pending from earlier L2 admissions before this round.
    pub hicache_prefetch_ops: Vec<HiCachePrefetchOp>,
}

// Hot-path per-step enum; kept inline to avoid per-step heap allocation.
#[allow(clippy::large_enum_variant)]
pub enum ScheduledWork {
    Standard(ScheduledStep),
    MtpRound(ScheduledMtpRound),
}

#[derive(Debug, Clone, Copy, Default)]
pub struct StepCommitStats {
    pub prefill_tokens: usize,
    pub decode_tokens: usize,
    pub finished_seqs: usize,
    pub mtp_rounds: usize,
    /// Exact number of draft tokens proposed (`k` per sequence-round).
    pub mtp_draft_proposed: usize,
    /// Exact number of draft tokens accepted by the target before EOS/stop/budget trimming (`j`).
    pub mtp_draft_accepted: usize,
    /// Exact number of accepted drafts delivered to users after tail trimming (`emitted.min(j)`).
    pub mtp_draft_delivered: usize,
    /// Speculative tokens actually committed/delivered (excludes undelivered tail after EOS/stop/max_tokens).
    pub mtp_accepted_tokens: usize,
    /// Raw verified speculative tokens (`j + 1` per round) before end-of-sequence/budget truncation.
    pub mtp_verified_tokens: usize,
    /// True when `rollback_seq_len` freed >= 1 physical KV block during an MTP round commit.
    pub rolled_back_kv_blocks: bool,
    /// True when >= 1 physical GDN/GDP slot was returned to `free_gdn_slots` during commit.
    pub freed_gdn_slots: bool,
}

pub struct ContinuousScheduler {
    pub(super) kv_pool: PagedKvPool,
    pub(super) hybrid_cache: Option<HybridPrefixCache>,
    pub(super) free_gdn_slots: VecDeque<i32>,
    pub(super) pending_released_gdn_slots: Vec<i32>,
    /// Scheduler-level L2 -> L1 HiCache DMA prefetch ops unconditionally drained into the very
    /// next dispatched GPU step so cancelling/skipping/preempting a sequence never drops DMA ops
    /// for L1 blocks already committed to `UnifiedRadixCache` / `HybridPrefixCache`.
    pub(super) pending_hicache_prefetch: Vec<HiCachePrefetchOp>,
    pub(super) free_mtp_slots: VecDeque<i32>,
    pub(super) max_concurrency: usize,
    pub(super) prefill_chunk: usize,
    pub(super) max_context: usize,
    pub(super) allow_prefix_reuse: bool,
    pub(super) disable_local_prefill_prefix_reuse: bool,
    pub(super) allow_jump_forward: bool,
    pub(super) mtp_steps: usize,
    pub(super) mtp_max_batch: usize,
    pub(super) adaptive_spec: AdaptiveSpecController,
    pending_cost: Option<spec_cost::PendingCost>,
    policy: policy::StepBudgetController,
    pub(super) uses_physical_kv_positions: bool,
    pub(super) supports_dynamic_k: bool,
    pub(super) uses_ngram_prefix_seed: bool,
    pub(super) eos_token_ids: Vec<i32>,
    pub(super) vocab_size: usize,
    pub(super) lpm_max_wait_steps: u64,
    pub(super) enqueue_seq: u64,
    pub(super) next_temp_embed_id: u64,
    pub(super) waiting: VecDeque<WaitingRequest>,
    pub(super) running: Vec<ActiveSequence>,
    lane: lane::LaneState,
    pub(super) detok_states: HashMap<u64, SeqDetokState>,
    pub(super) prefix_cache_hit_tokens: u64,
    pub(super) prefix_cache_total_prompt_tokens: u64,
    pub(super) prefix_cache_hits: u64,
    pub(super) prefix_cache_lookups: u64,
    pub(super) last_queue_wait_ms: f64,
    pub(super) avg_queue_wait_ms: f64,
    pub(super) queue_wait_samples: u64,
    pub(super) pd_pending_holds: HashMap<u64, pd_handoff::PendingPdPrefill>,
    pub(super) pd_held_prefills: HashMap<u64, pd_handoff::HeldPrefillEntry>,
    pub(super) pd_newly_held: Vec<PdNewlyHeld>,
    pub(super) pd_reserved_decodes: HashMap<u64, pd_handoff::ReservedPdDecode>,
}

impl ContinuousScheduler {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kv_pool: PagedKvPool,
        usable_gdn_slots: usize,
        max_concurrency: usize,
        prefill_chunk: usize,
        max_context: usize,
        allow_prefix_reuse: bool,
        mtp_steps: usize,
        mtp_max_batch: usize,
        eos_token_ids: Vec<i32>,
    ) -> Self {
        let max_conc = max_concurrency.max(1);
        let mut free_gdn_slots = VecDeque::with_capacity(usable_gdn_slots);
        for s in 0..usable_gdn_slots {
            free_gdn_slots.push_back(s as i32);
        }
        let mtp_slot_cap = if mtp_steps > 0 {
            mtp_max_batch.max(1)
        } else {
            max_conc
        };
        let mut free_mtp_slots = VecDeque::with_capacity(mtp_slot_cap);
        for s in 0..mtp_slot_cap {
            free_mtp_slots.push_back(s as i32);
        }
        Self {
            kv_pool,
            hybrid_cache: None,
            free_gdn_slots,
            pending_released_gdn_slots: Vec::new(),
            pending_hicache_prefetch: Vec::new(),
            free_mtp_slots,
            max_concurrency: max_conc,
            prefill_chunk: prefill_chunk.max(1),
            max_context,
            allow_prefix_reuse,
            disable_local_prefill_prefix_reuse: false,
            allow_jump_forward: true,
            mtp_steps,
            mtp_max_batch,
            adaptive_spec: AdaptiveSpecController::new(mtp_steps, false),
            pending_cost: None,
            policy: policy::StepBudgetController::default(),
            uses_physical_kv_positions: false,
            supports_dynamic_k: true,
            uses_ngram_prefix_seed: false,
            eos_token_ids,
            vocab_size: i32::MAX as usize,
            lpm_max_wait_steps: DEFAULT_LPM_MAX_WAIT_STEPS,
            enqueue_seq: 0,
            next_temp_embed_id: 1u64 << 62,
            waiting: VecDeque::new(),
            running: Vec::new(),
            lane: lane::LaneState::default(),
            detok_states: HashMap::new(),
            prefix_cache_hit_tokens: 0,
            prefix_cache_total_prompt_tokens: 0,
            prefix_cache_hits: 0,
            prefix_cache_lookups: 0,
            last_queue_wait_ms: 0.0,
            avg_queue_wait_ms: 0.0,
            queue_wait_samples: 0,
            pd_pending_holds: HashMap::new(),
            pd_held_prefills: HashMap::new(),
            pd_newly_held: Vec::new(),
            pd_reserved_decodes: HashMap::new(),
        }
    }

    /// Configures the model vocabulary size passed to `TokenMaskProvider::forced_tokens`.
    pub fn with_vocab_size(mut self, vocab_size: usize) -> Self {
        if vocab_size > 0 {
            self.vocab_size = vocab_size;
        }
        self
    }

    /// Configures declarative model-family execution invariants (physical KV position indexing
    /// for M-RoPE delta decoupling and dynamic-K speculative decoding eligibility).
    pub fn with_model_family(mut self, family: ModelFamily) -> Self {
        let caps = family.capabilities();
        self.uses_physical_kv_positions = caps.uses_physical_kv_positions;
        self.supports_dynamic_k = caps.supports_dynamic_k;
        self
    }

    /// Configures multi-node pipeline stage count so mixed prefill+decode scheduling streams full
    /// `prefill_chunk` waves across all stages instead of draining on 512-token chunks.
    pub fn with_pp_stages(mut self, pp_stages: usize) -> Self {
        self.policy.set_pp_stages(pp_stages);
        self
    }

    /// Configures waiting-queue request ordering (`Lpm` | `Fcfs` | `Priority`).
    pub fn with_schedule_policy(mut self, policy: SchedulePolicy) -> Self {
        self.policy.set_schedule_policy(policy);
        self
    }

    /// Configures the SGLang admission KV watermark multiplier (`--schedule-conservativeness`).
    pub fn with_schedule_conservativeness(mut self, factor: f32) -> Self {
        self.policy.set_conservativeness(factor);
        self
    }

    /// Applies a complete [`SchedulerPolicyConfig`] across waiting-queue policy, admission
    /// watermark, and attached hybrid state-cache eviction/checkpoint levels.
    pub fn with_scheduler_policy_config(mut self, cfg: &SchedulerPolicyConfig) -> Self {
        self.policy
            .set_schedule_policy(SchedulePolicy::from(cfg.schedule_policy));
        self.policy
            .set_conservativeness(cfg.schedule_conservativeness);
        let evict = match cfg.radix_eviction_policy {
            RadixEvictionPolicyKind::StateCost => RadixEvictionPolicy::StateCost,
            RadixEvictionPolicyKind::Lru => RadixEvictionPolicy::Lru,
        };
        let level = match cfg.hybrid_checkpoints_level {
            HybridCheckpointLevelKind::Minimal => HybridCheckpointLevel::Minimal,
            HybridCheckpointLevelKind::ForkEndpoint => HybridCheckpointLevel::ForkEndpoint,
            HybridCheckpointLevelKind::Chunked => HybridCheckpointLevel::Chunked,
        };
        self = self
            .with_radix_eviction_policy(evict)
            .with_hybrid_checkpoint_level(level);
        self
    }

    /// Enables or disables Adaptive Speculative Decoding (`plan.spec_dynamic`).
    pub fn with_spec_dynamic(mut self, enabled: bool) -> Self {
        self.adaptive_spec.set_enabled(enabled);
        self
    }

    /// Enables cached prompt-history seeding for model-free N-gram lookup drafters on prefix hits.
    pub fn with_ngram_prefix_seed(mut self, enabled: bool) -> Self {
        self.uses_ngram_prefix_seed = enabled;
        self
    }

    /// Registers intersected per-bucket captured speculative CUDA Graph widths so dynamic-K
    /// never selects an uncaptured width (Hard Zero-Eager Invariant).
    pub fn with_captured_spec_ks(mut self, captured_spec_ks: Vec<(usize, Vec<usize>)>) -> Self {
        self.adaptive_spec.set_captured_spec_ks(captured_spec_ks);
        self
    }

    /// Enables or disables grammar Jump-Forward multi-token ingest (disabled in PP mode where
    /// `ForcedSingleTokenMask` cannot be enforced on remote stage workers).
    pub fn with_jump_forward(mut self, enabled: bool) -> Self {
        self.allow_jump_forward = enabled;
        self
    }

    /// Runtime toggle for grammar Jump-Forward multi-token ingest.
    pub fn set_jump_forward(&mut self, enabled: bool) {
        self.allow_jump_forward = enabled;
    }

    pub(crate) fn prefix_reuse_enabled(&self) -> bool {
        self.allow_prefix_reuse
    }

    pub(crate) fn dynamic_spec_enabled(&self) -> bool {
        self.supports_dynamic_k && self.mtp_steps > 1 && self.adaptive_spec.is_enabled()
    }

    /// Records wall-clock microseconds spent in a Pure-Decode or Pure-Prefill GPU step.
    #[inline]
    pub fn observe_step_timing(&mut self, is_decode: bool, step_us: u64) {
        self.policy.observe_step_timing(is_decode, step_us);
    }

    /// Returns a lock-free scheduler telemetry snapshot (policy, phase, ITL & queue-wait quantiles).
    #[inline]
    pub fn scheduler_telemetry(&self) -> SchedulerMetricsSnapshot {
        self.policy.telemetry_snapshot(&self.running)
    }

    #[inline]
    pub(super) fn record_queue_wait_ms(&mut self, wait_ms: f64) {
        if !wait_ms.is_finite() || wait_ms < 0.0 {
            return;
        }
        self.policy.observe_queue_wait_ms(wait_ms);
        self.last_queue_wait_ms = wait_ms;
        if self.queue_wait_samples == 0 {
            self.avg_queue_wait_ms = wait_ms;
        } else {
            const QUEUE_WAIT_EMA_ALPHA: f64 = 0.20;
            self.avg_queue_wait_ms = self.avg_queue_wait_ms * (1.0 - QUEUE_WAIT_EMA_ALPHA)
                + wait_ms * QUEUE_WAIT_EMA_ALPHA;
        }
        self.queue_wait_samples = self.queue_wait_samples.saturating_add(1);
    }

    #[inline]
    pub fn last_queue_wait_ms(&self) -> f64 {
        self.last_queue_wait_ms
    }

    #[inline]
    pub fn avg_queue_wait_ms(&self) -> f64 {
        self.avg_queue_wait_ms
    }

    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    pub fn running_count(&self) -> usize {
        self.running.len()
    }

    pub fn waiting_count(&self) -> usize {
        self.waiting.len()
    }

    pub fn kv_blocks_free(&self) -> usize {
        self.kv_pool.free_blocks()
    }

    pub fn kv_blocks_total(&self) -> usize {
        self.kv_pool.total_blocks()
    }

    pub fn kv_utilization(&self) -> f64 {
        self.kv_pool.utilization()
    }

    /// Returns up to `max_hashes` hottest resident L1 + L2 prefix block hashes ordered by
    /// recency and pin refcount (served via `/v1/radix_digest` to the DP router).
    pub fn radix_digest(&self, max_hashes: usize) -> Vec<u64> {
        self.kv_pool.radix_digest(max_hashes)
    }

    #[inline]
    pub fn l1_cached_blocks(&self) -> usize {
        self.kv_pool.radix_cached_blocks()
    }

    #[inline]
    pub fn l2_cached_blocks(&self) -> usize {
        self.kv_pool.l2_cached_blocks()
    }

    #[inline]
    pub fn hicache_metrics(&self) -> HiCacheMetrics {
        self.kv_pool.hicache_metrics()
    }

    pub fn take_hicache_evict_ops(&mut self) -> Vec<HiCacheEvictOp> {
        self.kv_pool.take_evict_ops()
    }

    pub fn take_hicache_prefetch_ops(&mut self) -> Vec<HiCachePrefetchOp> {
        let mut ops = std::mem::take(&mut self.pending_hicache_prefetch);
        ops.extend(self.kv_pool.take_prefetch_ops());
        ops
    }

    /// Re-queues released GDN slots that were drained into a step consumed locally via
    /// OverlapScheduler v2 lookahead without dispatching a `WorkerCmd::Step`.
    pub fn requeue_released_gdn_slots(&mut self, slots: &[i32]) {
        if !slots.is_empty() {
            let mut restored =
                Vec::with_capacity(slots.len() + self.pending_released_gdn_slots.len());
            restored.extend_from_slice(slots);
            restored.append(&mut self.pending_released_gdn_slots);
            self.pending_released_gdn_slots = restored;
        }
    }

    /// Re-queues drained HiCache DMA ops that were not dispatched to GPU workers.
    pub fn requeue_hicache_ops(
        &mut self,
        evict_ops: &[HiCacheEvictOp],
        prefetch_ops: &[HiCachePrefetchOp],
    ) {
        self.kv_pool.requeue_evict_ops(evict_ops);
        if !prefetch_ops.is_empty() {
            let mut restored =
                Vec::with_capacity(prefetch_ops.len() + self.pending_hicache_prefetch.len());
            restored.extend_from_slice(prefetch_ops);
            restored.append(&mut self.pending_hicache_prefetch);
            self.pending_hicache_prefetch = restored;
        }
    }

    /// Returns the number of generated tokens for an active sequence (`None` if finished/absent).
    #[inline]
    pub fn active_generated_len(&self, seq_id: u64) -> Option<usize> {
        self.running
            .iter()
            .find(|s| s.req.id == seq_id)
            .map(|s| s.generated_tokens.len())
    }

    #[inline]
    pub(super) fn release_gdn_slot(&mut self, slot: i32) {
        if slot >= 0 {
            self.free_gdn_slots.push_back(slot);
            self.pending_released_gdn_slots.push(slot);
        }
    }

    #[inline]
    pub(crate) fn take_released_gdn_slots(&mut self) -> Vec<i32> {
        std::mem::take(&mut self.pending_released_gdn_slots)
    }

    pub(super) fn extra_kv_blocks_needed(
        &self,
        seq_id: u64,
        start_pos: usize,
        count: usize,
    ) -> usize {
        let end_pos = start_pos + count;
        let allocated = self.kv_pool.seq_len(seq_id);
        if end_pos <= allocated {
            return 0;
        }
        let bs = self.kv_pool.block_size();
        let needed_blocks = end_pos.div_ceil(bs);
        let cur_blocks = self.kv_pool.block_table(seq_id).map_or(0, |bt| bt.len());
        needed_blocks.saturating_sub(cur_blocks)
    }

    pub(super) fn can_ensure_kv(&self, seq_id: u64, start_pos: usize, count: usize) -> bool {
        self.extra_kv_blocks_needed(seq_id, start_pos, count) <= self.kv_pool.free_blocks()
    }

    /// Index of the running sequence to sacrifice when KV pressure forces a preemption.
    ///
    /// Under `--schedule-policy priority` this is the least-precedent sequence (largest
    /// `priority` value; latest `arrival_cycle` breaks ties). Otherwise it is the most recently
    /// added sequence (last index). Callers must guarantee `self.running` is non-empty.
    pub(super) fn pick_preemption_victim_idx(&self) -> usize {
        if self.policy.schedule_policy() == SchedulePolicy::Priority && self.running.len() > 1 {
            self.running
                .iter()
                .enumerate()
                .max_by(|(ia, sa), (ib, sb)| {
                    sa.req
                        .priority
                        .cmp(&sb.req.priority)
                        .then_with(|| sa.arrival_cycle.cmp(&sb.arrival_cycle))
                        .then_with(|| ia.cmp(ib))
                })
                .map_or(self.running.len() - 1, |(idx, _)| idx)
        } else {
            self.running.len() - 1
        }
    }

    pub(super) fn ensure_kv_slots(
        &mut self,
        seq_id: u64,
        start_pos: usize,
        count: usize,
    ) -> Result<Vec<i32>> {
        let end_pos = start_pos + count;
        let allocated = self.kv_pool.seq_len(seq_id);
        if end_pos > allocated {
            let _ = self.kv_pool.append_slots(seq_id, end_pos - allocated)?;
            self.sync_hybrid_evictions();
        }
        let bs = self.kv_pool.block_size();
        let bt = self
            .kv_pool
            .block_table(seq_id)
            .ok_or_else(|| anyhow::anyhow!("missing block table for seq {seq_id}"))?;
        let mut slots = Vec::with_capacity(count);
        for pos in start_pos..end_pos {
            let phys_block = bt[pos / bs];
            slots.push(phys_block * (bs as i32) + (pos % bs) as i32);
        }
        Ok(slots)
    }

    #[inline]
    pub(super) fn alloc_mtp_slot(&mut self) -> i32 {
        if self.mtp_steps == 0 {
            return self.free_mtp_slots.pop_front().unwrap_or(-1);
        }
        let cap = self.mtp_max_batch.max(1);
        while let Some(slot) = self.free_mtp_slots.pop_front() {
            if slot >= 0 && (slot as usize) < cap {
                return slot;
            }
        }
        -1
    }

    #[inline]
    pub(super) fn release_mtp_slot(&mut self, slot: i32) {
        if slot < 0 {
            return;
        }
        if self.mtp_steps > 0 && (slot as usize) >= self.mtp_max_batch.max(1) {
            return;
        }
        if !self.free_mtp_slots.contains(&slot) {
            self.free_mtp_slots.push_back(slot);
        }
    }

    // =========================================================================
    // Request Enqueue, Validation, Admission, Cancellation & Temp Embeddings
    // =========================================================================

    pub fn enqueue(&mut self, req: GenerateRequest) {
        let prompt_len = req.prompt_tokens.len();
        let exceeds_context = if req.sampling.max_tokens == 0 {
            prompt_len > self.max_context
        } else {
            prompt_len >= self.max_context
        };
        if exceeds_context {
            warn!(
                seq_id = req.id,
                prompt_len,
                max_context = self.max_context,
                max_tokens = req.sampling.max_tokens,
                "rejecting request whose prompt exceeds max_context"
            );
            let _ = req.tx.send(TokenOutput {
                token_id: -1,
                text_delta: String::new(),
                finish_reason: Some(FinishReason::Length),
                prompt_tokens: prompt_len,
                cached_tokens: 0,
                completion_tokens: 0,
                logprob_info: None,
                matched_stop: None,
            });
            return;
        }
        let block_size = self.kv_pool.block_size().max(1);
        let needed_blocks = prompt_len.div_ceil(block_size);
        let total_blocks = self.kv_pool.total_blocks();
        if needed_blocks > total_blocks {
            warn!(
                seq_id = req.id,
                prompt_len,
                needed_blocks,
                total_blocks,
                kv_capacity_tokens = total_blocks.saturating_mul(block_size),
                "rejecting request whose prompt exceeds total GPU KV cache capacity"
            );
            let _ = req.tx.send(TokenOutput {
                token_id: -1,
                text_delta: String::new(),
                finish_reason: Some(FinishReason::CapacityExceeded),
                prompt_tokens: prompt_len,
                cached_tokens: 0,
                completion_tokens: 0,
                logprob_info: None,
                matched_stop: None,
            });
            return;
        }
        let cycle = self.enqueue_seq;
        self.enqueue_seq += 1;
        self.waiting.push_back(WaitingRequest {
            req,
            enqueued_at_cycle: cycle,
            arrival_cycle: cycle,
            enqueued_at: Instant::now(),
            wait_steps: 0,
            bypassed_by_long: false,
            preempted_generated_tokens: Vec::new(),
        });
    }

    /// Returns whether enough free KV blocks and recurrent state slots exist right now to
    /// execute an isolated temporary embedding forward pass of `token_len` tokens.
    #[inline]
    pub fn can_alloc_temp_embed(&self, token_len: usize) -> bool {
        if token_len == 0 {
            return true;
        }
        let bs = self.kv_pool.block_size().max(1);
        !self.free_gdn_slots.is_empty() && token_len.div_ceil(bs) <= self.kv_pool.free_blocks()
    }

    /// Allocates isolated temporary KV blocks (bypassing RadixCache) and a temporary recurrent
    /// state slot for one `/v1/embeddings` forward sequence. Caller MUST invoke
    /// [`Self::free_temp_embed_seq`] immediately after extraction completes (even on error).
    pub fn alloc_temp_embed_seq(&mut self, token_len: usize) -> Result<TempEmbedAlloc> {
        if token_len == 0 {
            bail!("alloc_temp_embed_seq requires token_len > 0");
        }
        let temp_id = self.next_temp_embed_id;
        self.next_temp_embed_id = self.next_temp_embed_id.wrapping_add(1);
        let Some(gdn_slot) = self.free_gdn_slots.pop_front() else {
            bail!("no free recurrent state slots available for embedding request");
        };
        if let Err(e) = self.kv_pool.register_sequence(temp_id, &[], false) {
            self.free_gdn_slots.push_back(gdn_slot);
            return Err(e);
        }
        let slots = match self.kv_pool.append_slots(temp_id, token_len) {
            Ok(s) => s,
            Err(e) => {
                self.kv_pool.free_sequence(temp_id);
                self.free_gdn_slots.push_back(gdn_slot);
                return Err(e);
            }
        };
        self.sync_hybrid_evictions();
        let evict_ops = self.kv_pool.take_evict_ops();
        let bt = self.kv_pool.block_table(temp_id).unwrap_or(&[]).to_vec();
        Ok((temp_id, gdn_slot, slots, bt, evict_ops))
    }

    /// Releases temporary KV blocks and recurrent state slot allocated by
    /// [`Self::alloc_temp_embed_seq`].
    pub fn free_temp_embed_seq(&mut self, temp_id: u64, gdn_slot: i32) {
        self.kv_pool.free_sequence(temp_id);
        if gdn_slot >= 0 {
            self.release_gdn_slot(gdn_slot);
        }
    }

    /// Returns `true` when `w` is an `n > 1` sibling follower whose shared prefix `[0..replay_end)`
    /// is not yet cached and whose leader is still queued or prefilling before `replay_end`.
    pub(super) fn is_waiting_on_prefix_leader(&self, w: &WaitingRequest) -> bool {
        let Some(leader_id) = w.req.prefix_leader_id else {
            return false;
        };
        let bs = self.kv_pool.block_size();
        let prompt_len = w.req.prompt_tokens.len();
        if !self.allow_prefix_reuse || bs == 0 || prompt_len <= bs {
            return false;
        }
        let replay_blocks = (prompt_len - 1) / bs;
        let replay_end = replay_blocks * bs;

        let resident = self.peek_resident_hashes(
            &w.req.prompt_tokens,
            &w.req.vision_images,
            w.req.lora_hash(),
        );
        if resident.len() >= replay_blocks
            && self.peek_matched_prefix_blocks(&resident) >= replay_blocks
        {
            return false;
        }

        if self.waiting.iter().any(|peer| peer.req.id == leader_id) {
            return true;
        }
        if self
            .running
            .iter()
            .any(|seq| seq.req.id == leader_id && seq.prompt_processed < replay_end)
        {
            return true;
        }
        self.lane
            .jobs
            .iter()
            .any(|job| job.req.id == leader_id && job.computed_tokens < replay_end)
    }

    /// Promotes the first surviving sibling when a co-prefill leader exits or cancels.
    pub(super) fn promote_prefix_leader_followers(&mut self, removed_id: u64) {
        let mut new_leader_id: Option<u64> = None;
        for w in &mut self.waiting {
            if w.req.prefix_leader_id != Some(removed_id) {
                continue;
            }
            if w.req.cancel.is_cancelled() || w.req.tx.is_closed() {
                w.req.prefix_leader_id = None;
                continue;
            }
            match new_leader_id {
                None => {
                    new_leader_id = Some(w.req.id);
                    w.req.prefix_leader_id = None;
                }
                Some(nl) => {
                    w.req.prefix_leader_id = Some(nl);
                }
            }
        }
    }

    /// Immediately evicts any cancelled or disconnected requests from both queues (<10ms).
    pub fn evict_cancelled(&mut self) {
        let mut w_idx = 0;
        while w_idx < self.waiting.len() {
            if self.waiting[w_idx].req.cancel.is_cancelled()
                || self.waiting[w_idx].req.tx.is_closed()
            {
                if let Some(entry) = self.waiting.remove(w_idx) {
                    self.fail_pending_pd_hold(entry.req.id, "request cancelled in queue");
                    self.detok_states.remove(&entry.req.id);
                    self.promote_prefix_leader_followers(entry.req.id);
                }
            } else {
                w_idx += 1;
            }
        }

        self.evict_cancelled_running();
        let _ = self.cancel_idle_lane_jobs();
    }

    fn evict_cancelled_running(&mut self) {
        let mut i = 0;
        while i < self.running.len() {
            if self.running[i].req.cancel.is_cancelled() || self.running[i].req.tx.is_closed() {
                let seq = self.running.remove(i);
                if let Some((_, pin_hash)) = seq.pending_gdn_restore {
                    self.unpin_hybrid_hash(pin_hash);
                }
                self.fail_pending_pd_hold(seq.req.id, "request cancelled while running");
                self.detok_states.remove(&seq.req.id);
                self.adaptive_spec.remove_seq(seq.req.id);
                self.kv_pool.free_sequence(seq.req.id);
                self.release_gdn_slot(seq.gdn_slot);
                self.release_mtp_slot(seq.mtp_slot);
                self.promote_prefix_leader_followers(seq.req.id);
            } else {
                i += 1;
            }
        }
    }

    /// Aborts and clears every in-flight (`running`, `waiting`, and Prefill Lane) request when
    /// the coordinator exits abnormally or shuts down, releasing all KV/GDN/MTP slots.
    pub fn abort_all_requests(&mut self) -> usize {
        if self.has_active_lane_jobs() {
            self.disable_prefill_lane_and_requeue("coordinator exiting");
        }
        let mut aborted = 0usize;
        while let Some(entry) = self.waiting.pop_front() {
            entry.req.cancel.cancel();
            self.detok_states.remove(&entry.req.id);
            aborted += 1;
        }
        let running_ids: Vec<u64> = self.running.iter().map(|s| s.req.id).collect();
        for seq in &self.running {
            seq.req.cancel.cancel();
        }
        for &id in &running_ids {
            self.detok_states.remove(&id);
        }
        self.free_finished_seqs(&running_ids);
        aborted += running_ids.len();
        aborted += self.abort_all_pd_state();
        self.detok_states.clear();
        aborted
    }

    /// Defensive deadlock breaker: if the engine is idle yet `waiting` cannot be admitted,
    /// rejects blocking head-of-line requests with `FinishReason::CapacityExceeded`.
    pub fn reject_unadmittable_waiting(&mut self) -> usize {
        if !self.running.is_empty() || self.has_active_lane_jobs() || self.waiting.is_empty() {
            return 0;
        }
        if !self.free_gdn_slots.is_empty() && self.select_next_waiting_idx().is_some() {
            return 0;
        }
        let mut rejected = 0usize;
        while !self.waiting.is_empty() {
            // Under `--schedule-policy priority` the queue head is the smallest
            // `(priority, arrival_cycle)` entry, so that is the request actually blocking
            // admission; LPM/FCFS keep the aged-oldest selection.
            let victim_idx = if self.policy.schedule_policy() == SchedulePolicy::Priority {
                self.waiting
                    .iter()
                    .enumerate()
                    .min_by(|(_, wa), (_, wb)| {
                        wa.req
                            .priority
                            .cmp(&wb.req.priority)
                            .then_with(|| wa.arrival_cycle.cmp(&wb.arrival_cycle))
                    })
                    .map_or(0, |(idx, _)| idx)
            } else {
                self.waiting
                    .iter()
                    .enumerate()
                    .filter(|(_, w)| w.wait_steps >= self.lpm_max_wait_steps)
                    .min_by_key(|(_, w)| w.enqueued_at_cycle)
                    .map_or(0, |(idx, _)| idx)
            };
            let Some(entry) = self.waiting.remove(victim_idx) else {
                break;
            };
            let seq_id = entry.req.id;
            warn!(
                seq_id,
                prompt_len = entry.req.prompt_tokens.len(),
                free_blocks = self.kv_pool.free_blocks(),
                total_blocks = self.kv_pool.total_blocks(),
                free_gdn_slots = self.free_gdn_slots.len(),
                "rejecting un-admittable waiting request on idle engine to prevent deadlock"
            );
            let (prompt_tokens, cached_tokens, text_delta) = self
                .detok_states
                .remove(&seq_id)
                .map_or((entry.req.prompt_tokens.len(), 0, String::new()), |d| {
                    let tail = d.decoded_text[d.emitted_len..].to_string();
                    (d.prompt_len, d.cached_tokens, tail)
                });
            let _ = entry.req.tx.send(TokenOutput {
                token_id: -1,
                text_delta,
                finish_reason: Some(FinishReason::CapacityExceeded),
                prompt_tokens,
                cached_tokens,
                completion_tokens: entry.preempted_generated_tokens.len(),
                logprob_info: None,
                matched_stop: None,
            });
            self.fail_pending_pd_hold(seq_id, "capacity exceeded on idle engine");
            self.promote_prefix_leader_followers(seq_id);
            rejected += 1;
            if !self.waiting.is_empty()
                && !self.free_gdn_slots.is_empty()
                && self.select_next_waiting_idx().is_some()
            {
                break;
            }
        }
        rejected
    }

    pub(super) fn admit_waiting(&mut self) {
        self.sync_hybrid_evictions();

        // 1. Immediately complete zero-token prompts or max_tokens == 0 and drop cancelled entries.
        let mut i = 0;
        while i < self.waiting.len() {
            if self.waiting[i].req.cancel.is_cancelled() || self.waiting[i].req.tx.is_closed() {
                if let Some(entry) = self.waiting.remove(i) {
                    self.detok_states.remove(&entry.req.id);
                    self.promote_prefix_leader_followers(entry.req.id);
                }
                continue;
            }
            if self.waiting[i].req.prompt_tokens.is_empty() {
                if let Some(entry) = self.waiting.remove(i) {
                    self.detok_states.remove(&entry.req.id);
                    self.promote_prefix_leader_followers(entry.req.id);
                    let _ = entry.req.tx.send(TokenOutput {
                        token_id: -1,
                        text_delta: String::new(),
                        finish_reason: Some(FinishReason::Stop),
                        prompt_tokens: 0,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        logprob_info: None,
                        matched_stop: None,
                    });
                }
                continue;
            }
            if self.waiting[i].req.sampling.max_tokens == 0 {
                if let Some(entry) = self.waiting.remove(i) {
                    self.detok_states.remove(&entry.req.id);
                    self.promote_prefix_leader_followers(entry.req.id);
                    let prompt_tokens = entry.req.prompt_tokens.len();
                    let _ = entry.req.tx.send(TokenOutput {
                        token_id: -1,
                        text_delta: String::new(),
                        finish_reason: Some(FinishReason::Length),
                        prompt_tokens,
                        cached_tokens: 0,
                        completion_tokens: 0,
                        logprob_info: None,
                        matched_stop: None,
                    });
                }
                continue;
            }
            i += 1;
        }

        // 2. SGLang LPM / FCFS admission with AdmissionWatermark and anti-starvation aging.
        let mut admitted_any = false;
        while self.running.len() + self.lane_active_jobs() < self.max_concurrency
            && !self.free_gdn_slots.is_empty()
            && !self.waiting.is_empty()
        {
            let Some(best_idx) = self.select_next_waiting_idx() else {
                break;
            };
            let Some(entry) = self.waiting.remove(best_idx) else {
                break;
            };
            let chosen_id = entry.req.id;
            let chosen_cycle = entry.enqueued_at_cycle;
            let chosen_is_long = entry.req.prompt_tokens.len() > SJF_SHORT_PROMPT_TOKENS;
            let wait_ms = entry.enqueued_at.elapsed().as_secs_f64() * 1000.0;
            self.record_queue_wait_ms(wait_ms);
            admitted_any = true;

            for idx in 0..self.waiting.len() {
                if self.waiting[idx].req.prefix_leader_id == Some(chosen_id)
                    || self.is_waiting_on_prefix_leader(&self.waiting[idx])
                {
                    continue;
                }
                let w = &mut self.waiting[idx];
                if w.enqueued_at_cycle < chosen_cycle {
                    w.wait_steps = w.wait_steps.saturating_add(1);
                }
                if chosen_is_long && w.req.prompt_tokens.len() <= SJF_SHORT_PROMPT_TOKENS {
                    w.bypassed_by_long = true;
                }
            }

            let req = entry.req;
            let seq_id = req.id;
            let plan = match self.register_admitted_prefix(
                seq_id,
                &req.prompt_tokens,
                &req.vision_images,
                req.lora_hash(),
            ) {
                Ok(res) => res,
                Err(e) => {
                    warn!(seq_id, error = %e, "failed to register KV sequence");
                    self.fail_pending_pd_hold(seq_id, "failed to register KV sequence");
                    self.detok_states.remove(&seq_id);
                    self.promote_prefix_leader_followers(seq_id);
                    continue;
                }
            };
            let Some(gdn_slot) = self.free_gdn_slots.pop_front() else {
                self.kv_pool.free_sequence(seq_id);
                if let Some((_, pin_hash)) = plan.pending_gdn_restore {
                    self.unpin_hybrid_hash(pin_hash);
                }
                self.detok_states.remove(&seq_id);
                self.promote_prefix_leader_followers(seq_id);
                break;
            };
            let mtp_slot = if self.mtp_steps > 0 && !Self::supports_spec_request(&req) {
                -1
            } else {
                self.alloc_mtp_slot()
            };
            let all_tokens = req.prompt_tokens.clone();
            let mut penalty_counts = HashMap::new();
            if req.sampling.has_penalties_or_bias() {
                for &t in &req.prompt_tokens {
                    if t >= 0 {
                        penalty_counts.entry(t).or_insert(0i32);
                    }
                }
                for &t in &entry.preempted_generated_tokens {
                    if t >= 0 {
                        *penalty_counts.entry(t).or_insert(0i32) += 1;
                    }
                }
            }
            self.detok_states.entry(seq_id).or_insert_with(|| {
                SeqDetokState::new(
                    req.prompt_tokens.len(),
                    plan.cached_tokens,
                    req.sampling.stop_strings.clone(),
                    req.tx.clone(),
                )
            });
            let initial_uncached_tokens =
                req.prompt_tokens.len().saturating_sub(plan.cached_tokens);
            let restored_prefix_hash = plan.pending_gdn_restore.map(|(_, h)| h);
            self.running.push(ActiveSequence {
                req,
                gdn_slot,
                mtp_slot,
                needs_gdn_reset: plan.needs_gdn_reset,
                needs_engram_seed: false,
                needs_penalty_seed: false,
                needs_ngram_prefix_seed: self.uses_ngram_prefix_seed
                    && mtp_slot >= 0
                    && plan.cached_tokens > 0,
                pending_gdn_restore: plan.pending_gdn_restore,
                restored_prefix_hash,
                checkpoint_targets: plan.checkpoint_targets,
                periodic_checkpoints: plan.periodic_checkpoints,
                split_checkpoints: plan.split_checkpoints,
                prompt_processed: plan.cached_tokens,
                initial_uncached_tokens,
                admitted_at: entry.enqueued_at,
                arrival_cycle: entry.arrival_cycle,
                last_token_at: None,
                kv_len: plan.cached_tokens,
                mtp_ready: false,
                generated_tokens: entry.preempted_generated_tokens,
                all_tokens,
                penalty_counts,
                last_logprob: None,
            });
        }

        // 3. Age waiting requests once per step when running slots are saturated.
        if !admitted_any {
            for idx in 0..self.waiting.len() {
                if self.is_waiting_on_prefix_leader(&self.waiting[idx]) {
                    continue;
                }
                self.waiting[idx].wait_steps = self.waiting[idx].wait_steps.saturating_add(1);
            }
        }
    }

    // =========================================================================
    // Main Pure-Phase Step Scheduler Entrypoint
    // =========================================================================

    /// Admits waiting requests (LPM/FCFS + watermark + anti-starvation) and constructs the next
    /// Pure Prefill, Pure MTP Round, or Pure Decode step (never mixed P+D batching).
    pub fn schedule_next(&mut self) -> Option<ScheduledWork> {
        let work = self.schedule_next_inner();
        if let Some(ref w) = work {
            Self::trace_scheduled_work(w);
        }
        work
    }

    fn schedule_next_inner(&mut self) -> Option<ScheduledWork> {
        self.evict_cancelled();
        self.admit_waiting();

        if self.running.is_empty() {
            self.policy.reset_turns();
            return None;
        }

        // Strict Pure Prefill / Pure Jump-Forward / Pure MTP / Pure Decode phase separation!
        let any_prefilling = self.running.iter().any(|s| s.is_prefilling());
        if any_prefilling {
            let mixed = self.running.iter().any(|s| !s.is_prefilling());
            if mixed
                && self.decoders_fit()
                && self
                    .policy
                    .decode_due(&self.running, self.prefill_chunk, Instant::now())
            {
                if let Some(work) = self.next_decode() {
                    self.policy.prefill_yields += 1;
                    self.policy.after_decode_yield();
                    return Some(work);
                }
                self.policy.clear_prefill_turn();
            } else if mixed && !self.decoders_fit() {
                self.policy.clear_prefill_turn();
            }
            let budget = self.policy.prefill_budget(self.prefill_chunk, mixed);
            if let Some(step) = self.build_prefill_step(budget) {
                let produces_output = step.seqs.iter().any(|s| s.produces_output);
                let active_decoders = self.running.iter().filter(|s| !s.is_prefilling()).count();
                self.policy
                    .after_prefill(mixed, produces_output, active_decoders, Instant::now());
                return Some(ScheduledWork::Standard(step));
            }
            let any_decoding = self.running.iter().any(|s| !s.is_prefilling());
            if any_decoding {
                for idx in (0..self.running.len()).rev() {
                    if self.running[idx].is_prefilling() {
                        self.preempt_running_at(idx);
                    }
                }
            } else {
                while self.running.len() > 1 {
                    let victim_idx = self.pick_preemption_victim_idx();
                    self.preempt_running_at(victim_idx);
                    if let Some(step) = self.build_prefill_step(self.prefill_chunk) {
                        return Some(ScheduledWork::Standard(step));
                    }
                }
                if self.has_active_lane_jobs() {
                    if !self.running.is_empty() {
                        self.preempt_running_at(0);
                    }
                    return None;
                }
                if let Some(seq) = self.running.pop() {
                    warn!(
                        seq_id = seq.req.id,
                        prompt_len = seq.req.prompt_tokens.len(),
                        free_blocks = self.kv_pool.free_blocks(),
                        total_blocks = self.kv_pool.total_blocks(),
                        "KV pressure: failing single prefilling sequence that exceeds free KV capacity"
                    );
                    if let Some((_, pin_hash)) = seq.pending_gdn_restore {
                        self.unpin_hybrid_hash(pin_hash);
                    }
                    self.kv_pool.free_sequence(seq.req.id);
                    self.fail_pending_pd_hold(
                        seq.req.id,
                        "KV pool capacity exceeded during prefill",
                    );
                    self.adaptive_spec.remove_seq(seq.req.id);
                    let (prompt_tokens, cached_tokens, text_delta) = self
                        .detok_states
                        .remove(&seq.req.id)
                        .map_or((seq.req.prompt_tokens.len(), 0, String::new()), |d| {
                            let tail = d.decoded_text[d.emitted_len..].to_string();
                            (d.prompt_len, d.cached_tokens, tail)
                        });
                    self.release_gdn_slot(seq.gdn_slot);
                    self.release_mtp_slot(seq.mtp_slot);
                    let _ = seq.req.tx.send(TokenOutput {
                        token_id: -1,
                        text_delta,
                        finish_reason: Some(FinishReason::CapacityExceeded),
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens: seq.generated_tokens.len(),
                        logprob_info: None,
                        matched_stop: None,
                    });
                }
                return None;
            }
        }
        self.policy.clear_prefill_turn();
        if let Some(jf_step) = self.build_jump_forward_step() {
            return Some(ScheduledWork::Standard(jf_step));
        }
        self.make_decode_space()?;
        self.next_decode()
    }
}

pub(super) fn pack_block_tables(rows: &[Vec<i32>], max_blocks: usize) -> Vec<i32> {
    let mut flat = vec![-1i32; rows.len() * max_blocks];
    for (row, bt) in rows.iter().enumerate() {
        flat[row * max_blocks..row * max_blocks + bt.len()].copy_from_slice(bt);
    }
    flat
}

#[cfg(test)]
#[path = "mtp_tests.rs"]
mod mtp_tests;

#[cfg(test)]
#[path = "hardening_tests.rs"]
mod hardening_tests;

#[cfg(test)]
#[path = "ngram_seed_tests.rs"]
mod ngram_seed_tests;

#[cfg(test)]
#[path = "hybrid_checkpoint_tests.rs"]
mod hybrid_checkpoint_tests;

#[cfg(test)]
#[path = "prefix_share_tests.rs"]
mod prefix_share_tests;

#[cfg(test)]
#[path = "priority_tests.rs"]
mod priority_tests;
