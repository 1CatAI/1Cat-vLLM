// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Continuous Batching Scheduler with Pure Prefill/Decode Separation,
// SGLang LPM Admission, Sparse Hybrid Checkpoints, Immediate Cancellation & MTP k=1..4.

mod adaptive_spec;
mod admit;
mod batch;
mod commit;
mod commit_mtp;
mod detokenizer;
pub(crate) mod hybrid_checkpoint;
mod lane;
mod lane_demote;
mod policy;
mod prefix;
mod shared_prefill;
mod spec_cost;
mod suffix_draft;
mod suffix_round;
mod vision_prefix;

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use anyhow::Result;
use onecat_kv::{
    HiCacheEvictOp, HiCacheMetrics, HiCachePrefetchOp, HybridPrefixCache, PagedKvPool,
};
use onecat_models::{MtpRoundInput, StepInput};
use onecat_plan::ModelFamily;
use tracing::warn;

use crate::request::{
    CancellationToken, FinishReason, GenerateRequest, SamplingParams, TokenMaskProvider,
    TokenOutput,
};

pub use self::adaptive_spec::AdaptiveSpecController;
use self::detokenizer::SeqDetokState;
pub use self::detokenizer::{DeferredToken, decode_token_with_raw_bytes};
pub use self::lane::LaneChunkTask;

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
    pub(super) enqueued_at: Instant,
    pub(super) wait_steps: u64,
    pub(super) bypassed_by_long: bool,
    /// Set while an in-flight prompt is prefilling a long prefix this request shares.
    pub(super) shared_hold: Option<shared_prefill::SharedPrefillHold>,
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
    /// True when a model-free N-gram drafter must reset & seed `mtp_slot` from cached prompt
    /// history before its first uncached prefill chunk (`start > 0`).
    pub(super) needs_ngram_prefix_seed: bool,
    /// `(src_prefix_gdn_slot, pinned_block_hash)` to restore via D2D before first prefill chunk.
    pub(super) pending_gdn_restore: Option<(i32, u64)>,
    /// Sorted token offsets (shared-prefix RadixTree splits + replay + periodic) for sparse GDN save.
    pub(super) checkpoint_targets: Vec<usize>,
    /// Subset of `checkpoint_targets` that are interior periodic checkpoints (`CheckpointTier::Periodic`).
    pub(super) periodic_checkpoints: Vec<usize>,
    pub(super) prompt_processed: usize,
    /// True logical KV length committed for this sequence (may be <= kv_pool.seq_len after MTP lookahead).
    pub(super) kv_len: usize,
    /// True iff MTP KV cache is strictly synchronized at `kv_len` and `(m_{kv_len-1}, draft_0)` is valid.
    pub(super) mtp_ready: bool,
    pub(super) generated_tokens: Vec<i32>,
    pub(super) all_tokens: Vec<i32>,
    /// Incrementally maintained unique token counts (`0` = prompt-only, `>0` = generated count),
    /// populated ONLY when `req.sampling.has_penalties_or_bias()` is true (O(1) update per token).
    pub(super) penalty_counts: HashMap<i32, i32>,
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
    /// Drafts came from the suffix drafter (`round.external_drafts`), not the model drafter.
    pub suffix_round: bool,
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
    /// Sequence-rounds verified from suffix drafts, and their proposed/accepted draft tokens.
    pub suffix_rounds: usize,
    pub suffix_draft_proposed: usize,
    pub suffix_draft_accepted: usize,
}

pub struct ContinuousScheduler {
    pub(super) kv_pool: PagedKvPool,
    pub(super) hybrid_cache: Option<HybridPrefixCache>,
    pub(super) free_gdn_slots: VecDeque<i32>,
    pub(super) pending_released_gdn_slots: Vec<i32>,
    /// Scheduler-level L2 -> L1 HiCache DMA prefetch ops unconditionally drained into the very
    /// next dispatched GPU step so cancelling/skipping/preempting a sequence never drops DMA ops
    /// for L1 blocks already committed to `RadixCache` / `HybridPrefixCache`.
    pub(super) pending_hicache_prefetch: Vec<HiCachePrefetchOp>,
    pub(super) free_mtp_slots: VecDeque<i32>,
    pub(super) max_concurrency: usize,
    pub(super) prefill_chunk: usize,
    pub(super) max_context: usize,
    pub(super) allow_prefix_reuse: bool,
    pub(super) allow_jump_forward: bool,
    pub(super) mtp_steps: usize,
    pub(super) mtp_max_batch: usize,
    pub(super) adaptive_spec: AdaptiveSpecController,
    pub(super) suffix: suffix_draft::SuffixDrafter,
    pending_cost: Option<spec_cost::PendingCost>,
    policy: policy::StepPolicy,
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
            allow_jump_forward: true,
            mtp_steps,
            mtp_max_batch,
            adaptive_spec: AdaptiveSpecController::new(mtp_steps, false),
            suffix: suffix_draft::SuffixDrafter::default(),
            pending_cost: None,
            policy: policy::StepPolicy::default(),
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

    /// Enables or disables Adaptive Speculative Decoding (`plan.spec_dynamic`).
    pub fn with_spec_dynamic(mut self, enabled: bool) -> Self {
        self.adaptive_spec.set_enabled(enabled);
        self
    }

    /// Opt-in suffix drafts (`OnecatEngine::set_suffix_drafts`): `enabled` is the runtime switch,
    /// `supported` that every runner verifies host drafts and the engine is single-node.
    pub fn with_suffix_drafts(mut self, enabled: Arc<AtomicBool>, supported: bool) -> Self {
        self.suffix = suffix_draft::SuffixDrafter::new(enabled, supported);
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

    #[inline]
    pub(super) fn record_queue_wait_ms(&mut self, wait_ms: f64) {
        if !wait_ms.is_finite() || wait_ms < 0.0 {
            return;
        }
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
    pub(super) fn take_released_gdn_slots(&mut self) -> Vec<i32> {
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

    /// Admits waiting requests (LPM + anti-starvation) and constructs the next Pure Prefill,
    /// Pure MTP Round, or Pure Decode step (never mixed P+D batching).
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
            if mixed && self.decoders_fit() && self.policy.decode_due() {
                if let Some(work) = self.next_decode() {
                    self.policy.prefill_yields += 1;
                    return Some(work);
                }
                self.policy.clear_prefill_turn();
            } else if mixed && !self.decoders_fit() {
                self.policy.clear_prefill_turn();
            }
            let budget = self.policy.prefill_budget(self.prefill_chunk, mixed);
            if let Some(step) = self.build_prefill_step(budget) {
                let produces_output = step.seqs.iter().any(|s| s.produces_output);
                self.policy.after_prefill(mixed, produces_output);
                return Some(ScheduledWork::Standard(step));
            }
            // KV pressure blocked all pending prefill chunks: preempt blocked prefilling sequences
            // back to `waiting` so active decoding sequences can finish and release KV blocks,
            // preventing a tight-KV scheduler livelock.
            let any_decoding = self.running.iter().any(|s| !s.is_prefilling());
            if any_decoding {
                for idx in (0..self.running.len()).rev() {
                    if self.running[idx].is_prefilling() {
                        self.preempt_running_at(idx);
                    }
                }
            } else {
                while self.running.len() > 1 {
                    let last_idx = self.running.len() - 1;
                    self.preempt_running_at(last_idx);
                    if let Some(step) = self.build_prefill_step(self.prefill_chunk) {
                        return Some(ScheduledWork::Standard(step));
                    }
                }
                // Prefill Lane jobs hold pre-allocated KV blocks outside `self.running`; preempt
                // the blocked main-path prefiller back to `waiting` instead of terminating it so
                // lane job(s) finish, decode, and release KV blocks for fair serial completion.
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
#[path = "shared_prefill_tests.rs"]
mod shared_prefill_tests;
