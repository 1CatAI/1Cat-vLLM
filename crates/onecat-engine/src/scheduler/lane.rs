// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Same-GPU Mini-PD `WaitingForLane` Prefill Lane State Machine.

use std::collections::HashMap;
use std::time::Instant;

use onecat_kv::CheckpointTier;
use onecat_models::{PrefillLaneChunkInput, StepInput};
use onecat_plan::{PrefillLanePlan, PrefillLaneTier};
use tracing::warn;

use crate::request::{GenerateRequest, VisionImageInput};

use super::detokenizer::SeqDetokState;
use super::vision_prefix::{
    commit_kv_prefix, common_multimodal_prefix_len, last_block_hash_for_prefix,
};
use super::{ActiveSequence, ContinuousScheduler, WaitingRequest};

/// One long-prompt request admitted into `WaitingForLane` with disjoint pre-allocated KV blocks,
/// a logical GDN slot, and an optional MTP slot until `[0 .. target_lane_tokens)` finish on lane.
pub(super) struct LaneJob {
    pub(super) req: GenerateRequest,
    pub(super) gdn_slot: i32,
    pub(super) mtp_slot: i32,
    pub(super) needs_gdn_reset: bool,
    pub(super) pending_gdn_restore: Option<(i32, u64)>,
    pub(super) restored_prefix_hash: Option<u64>,
    pub(super) in_flight_pin_hash: Option<u64>,
    pub(super) in_flight_gdn_save: Option<(usize, i32, u64, CheckpointTier)>,
    pub(super) checkpoint_targets: Vec<usize>,
    pub(super) periodic_checkpoints: Vec<usize>,
    pub(super) split_checkpoints: Vec<usize>,
    pub(super) computed_tokens: usize,
    pub(super) target_lane_tokens: usize,
    pub(super) preempted_generated_tokens: Vec<i32>,
    pub(super) in_flight: bool,
}

/// One chunk dispatched asynchronously to `LaneWorkerPool` on a Green Context SM partition.
#[derive(Debug, Clone)]
pub struct LaneChunkTask {
    pub req_id: u64,
    pub next_computed_tokens: usize,
    pub input: PrefillLaneChunkInput,
}

#[derive(Default)]
pub(super) struct LaneState {
    pub(super) plan: Option<PrefillLanePlan>,
    pub(super) jobs: Vec<LaneJob>,
    pub(super) rr_cursor: usize,
    pub(super) chunks_completed: u64,
    pub(super) tokens_prefilled: u64,
    pub(super) aborted_jobs: u64,
}

fn build_penalty_counts(req: &GenerateRequest, generated: &[i32]) -> HashMap<i32, i32> {
    let mut counts = HashMap::new();
    if req.sampling.has_penalties_or_bias() {
        for &t in req.prompt_tokens.iter().filter(|&&t| t >= 0) {
            counts.entry(t).or_insert(0i32);
        }
        for &t in generated.iter().filter(|&&t| t >= 0) {
            *counts.entry(t).or_insert(0i32) += 1;
        }
    }
    counts
}

impl ContinuousScheduler {
    pub fn with_prefill_lane(mut self, plan: PrefillLanePlan) -> Self {
        self.lane.plan = Some(plan);
        self
    }

    #[inline]
    pub fn prefill_lane_enabled(&self) -> bool {
        self.lane.plan.as_ref().is_some_and(|p| p.enabled)
    }

    pub fn disable_prefill_lane(&mut self, reason: impl Into<String>) {
        if let Some(ref mut plan) = self.lane.plan {
            plan.disable(reason);
        }
    }

    fn requeue_lane_job_to_waiting(&mut self, mut job: LaneJob) {
        let cancelled = job.req.cancel.is_cancelled() || job.req.tx.is_closed();
        let req_id = job.req.id;
        self.release_lane_job_slots(&mut job);
        if cancelled {
            self.lane.aborted_jobs = self.lane.aborted_jobs.saturating_add(1);
            self.promote_prefix_leader_followers(req_id);
            return;
        }
        let cycle = self.enqueue_seq;
        self.enqueue_seq += 1;
        self.waiting.push_front(WaitingRequest {
            req: job.req,
            enqueued_at_cycle: cycle,
            enqueued_at: Instant::now(),
            wait_steps: self.lpm_max_wait_steps,
            bypassed_by_long: false,
            preempted_generated_tokens: job.preempted_generated_tokens,
        });
    }

    /// Disables Prefill Lane offload and requeues any unfinished lane jobs back onto Main Path.
    pub fn disable_prefill_lane_and_requeue(&mut self, reason: impl Into<String>) {
        self.disable_prefill_lane(reason);
        let jobs = std::mem::take(&mut self.lane.jobs);
        self.lane.rr_cursor = 0;
        for job in jobs.into_iter().rev() {
            self.requeue_lane_job_to_waiting(job);
        }
    }

    #[inline]
    pub fn has_active_lane_jobs(&self) -> bool {
        !self.lane.jobs.is_empty()
    }

    /// Returns whether at least one admitted lane job is idle and still has tokens to prefill.
    #[inline]
    pub fn has_pending_lane_work(&self) -> bool {
        self.lane
            .jobs
            .iter()
            .any(|j| !j.in_flight && j.computed_tokens < j.target_lane_tokens)
    }

    #[inline]
    pub fn lane_active_jobs(&self) -> usize {
        self.lane.jobs.len()
    }

    /// Returns `(active_jobs, chunks_completed, tokens_prefilled, aborted_jobs)`.
    #[inline]
    pub fn lane_metrics(&self) -> (usize, u64, u64, u64) {
        let l = &self.lane;
        (
            l.jobs.len(),
            l.chunks_completed,
            l.tokens_prefilled,
            l.aborted_jobs,
        )
    }

    pub(super) fn remove_lane_job_at(&mut self, pos: usize) -> LaneJob {
        let job = self.lane.jobs.remove(pos);
        if pos < self.lane.rr_cursor {
            self.lane.rr_cursor -= 1;
        }
        self.lane.rr_cursor = self
            .lane
            .rr_cursor
            .checked_rem(self.lane.jobs.len())
            .unwrap_or(0);
        job
    }

    fn release_lane_job_slots(&mut self, job: &mut LaneJob) {
        if let Some((_, pin_hash)) = job.pending_gdn_restore.take() {
            self.unpin_hybrid_hash(pin_hash);
        }
        if let Some(pin_hash) = job.in_flight_pin_hash.take() {
            self.unpin_hybrid_hash(pin_hash);
        }
        if let Some((_, dst_prefix_slot, _, _)) = job.in_flight_gdn_save.take()
            && let Some(ref mut hc) = self.hybrid_cache
        {
            hc.recycle_gdn_slot(dst_prefix_slot);
        }
        self.detok_states.remove(&job.req.id);
        self.kv_pool.free_sequence(job.req.id);
        self.release_gdn_slot(job.gdn_slot);
        self.release_mtp_slot(job.mtp_slot);
        job.gdn_slot = -1;
        job.mtp_slot = -1;
    }

    pub(super) fn collect_lane_split_boundaries(
        &mut self,
        prompt_tokens: &[i32],
        images: &[VisionImageInput],
        tenant: u64,
        bs: usize,
        splits: &mut Vec<usize>,
    ) {
        let has_hybrid = self.hybrid_cache.is_some();
        for peer in &mut self.lane.jobs {
            let peer_prompt = &peer.req.prompt_tokens;
            if peer.req.lora_hash() != tenant || peer_prompt.len() <= bs {
                continue;
            }
            let common_toks = common_multimodal_prefix_len(
                peer_prompt,
                &peer.req.vision_images,
                prompt_tokens,
                images,
            );
            let aligned = (common_toks.min(prompt_tokens.len() - 1) / bs) * bs;
            if aligned >= bs.saturating_mul(2) {
                splits.push(aligned);
                if has_hybrid
                    && peer.computed_tokens < aligned
                    && aligned <= peer.target_lane_tokens
                {
                    if let Ok(p_idx) = peer.periodic_checkpoints.binary_search(&aligned) {
                        peer.periodic_checkpoints.remove(p_idx);
                    }
                    if peer.checkpoint_targets.binary_search(&aligned).is_err() {
                        peer.checkpoint_targets.push(aligned);
                        peer.checkpoint_targets.sort_unstable();
                    }
                    if peer.split_checkpoints.binary_search(&aligned).is_err() {
                        peer.split_checkpoints.push(aligned);
                        peer.split_checkpoints.sort_unstable();
                    }
                }
            }
        }
    }

    pub(super) fn promote_lane_job_to_running(&mut self, job: LaneJob) {
        let penalty_counts = build_penalty_counts(&job.req, &job.preempted_generated_tokens);
        let all_tokens = job.req.prompt_tokens.clone();
        let initial_uncached_tokens = job
            .req
            .prompt_tokens
            .len()
            .saturating_sub(job.computed_tokens);
        self.running.push(ActiveSequence {
            req: job.req,
            gdn_slot: job.gdn_slot,
            mtp_slot: job.mtp_slot,
            needs_gdn_reset: job.needs_gdn_reset,
            needs_ngram_prefix_seed: self.uses_ngram_prefix_seed
                && job.mtp_slot >= 0
                && job.computed_tokens > 0,
            pending_gdn_restore: job.pending_gdn_restore,
            restored_prefix_hash: job.restored_prefix_hash,
            checkpoint_targets: job.checkpoint_targets,
            periodic_checkpoints: job.periodic_checkpoints,
            split_checkpoints: job.split_checkpoints,
            prompt_processed: job.computed_tokens,
            initial_uncached_tokens,
            admitted_at: std::time::Instant::now(),
            kv_len: job.computed_tokens,
            mtp_ready: false,
            generated_tokens: job.preempted_generated_tokens,
            all_tokens,
            penalty_counts,
        });
    }

    /// Drains all idle (`!job.in_flight`) Prefill Lane jobs and promotes each directly into
    /// `self.running`, preserving `computed_tokens`, pre-allocated KV blocks, `gdn_slot`,
    /// `mtp_slot`, `checkpoint_targets`, `pending_gdn_restore`, and `needs_gdn_reset` with zero
    /// wasted compute.
    pub(crate) fn coalesce_lane_burst_to_main(&mut self) -> usize {
        let mut promoted = 0usize;
        let mut idx = 0usize;
        while idx < self.lane.jobs.len() {
            if self.lane.jobs[idx].in_flight {
                idx += 1;
                continue;
            }
            if self.lane.jobs[idx].req.cancel.is_cancelled()
                || self.lane.jobs[idx].req.tx.is_closed()
            {
                self.abort_lane_job_at(idx);
                continue;
            }
            let job = self.remove_lane_job_at(idx);
            self.promote_lane_job_to_running(job);
            promoted += 1;
        }
        promoted
    }

    fn is_long_burst_coalesce_ready(&self, min_prompt_tokens: usize) -> bool {
        let has_active_decoders = self.running.iter().any(|s| !s.is_prefilling());
        if has_active_decoders {
            return false;
        }
        let mut long_waiting = 0usize;
        let mut short_waiting = 0usize;
        for w in &self.waiting {
            if w.req.cancel.is_cancelled() || w.req.tx.is_closed() {
                continue;
            }
            if w.req.prompt_tokens.len() >= min_prompt_tokens {
                if !self.is_waiting_on_prefix_leader(w) {
                    long_waiting += 1;
                }
            } else {
                short_waiting += 1;
            }
        }
        short_waiting == 0 && self.lane.jobs.len() + self.running.len() + long_waiting >= 4
    }

    fn abort_lane_job_at(&mut self, pos: usize) {
        let mut job = self.remove_lane_job_at(pos);
        let req_id = job.req.id;
        self.release_lane_job_slots(&mut job);
        self.lane.aborted_jobs = self.lane.aborted_jobs.saturating_add(1);
        self.promote_prefix_leader_followers(req_id);
    }

    fn rollback_lane_prefix(&mut self, seq_id: u64, restore: Option<(i32, u64)>) {
        self.kv_pool.free_sequence(seq_id);
        if let Some((_, pin_hash)) = restore {
            self.unpin_hybrid_hash(pin_hash);
        }
    }

    fn lane_prefix_fits(
        &self,
        req: &GenerateRequest,
        plan: &PrefillLanePlan,
        headroom: usize,
    ) -> bool {
        let (bs, prompt_len) = (self.kv_pool.block_size().max(1), req.prompt_tokens.len());
        if prompt_len < 2 || !plan.should_offload(prompt_len) {
            return false;
        }
        let (toks, imgs, tenant) = (&req.prompt_tokens, &req.vision_images, req.lora_hash());
        let (cached_blocks, newly_pinned) = if !self.allow_prefix_reuse {
            (0, 0)
        } else if self.kv_pool.has_hicache() {
            let m = self.peek_resident_with_l2(toks, imgs, tenant);
            if m.l2_blocks > 0 {
                return false;
            }
            let l1 = self.peek_matched_prefix_blocks(&m.hashes[..m.l1_blocks]);
            (
                l1,
                self.kv_pool.count_unpinned_prefix_blocks(&m.hashes[..l1]),
            )
        } else {
            let res = self.peek_resident_hashes(toks, imgs, tenant);
            let mb = self.peek_matched_prefix_blocks(&res);
            (mb, self.kv_pool.count_unpinned_prefix_blocks(&res[..mb]))
        };
        let cached_toks = cached_blocks.saturating_mul(bs);
        if prompt_len.saturating_sub(cached_toks) < plan.min_prompt_tokens
            || cached_toks >= prompt_len - 1
        {
            return false;
        }
        let new_blocks = prompt_len.div_ceil(bs).saturating_sub(cached_blocks);
        let free = self.effective_free_kv_blocks();
        free >= newly_pinned
            .saturating_add(new_blocks)
            .saturating_add(headroom)
            && (!self.kv_pool.has_hicache()
                || new_blocks <= free.saturating_sub(self.kv_pool.radix_evictable_blocks()))
    }

    /// Scans `waiting` for eligible long pure-text prompts and admits them into `WaitingForLane`,
    /// pre-allocating disjoint KV blocks and a logical GDN slot while reserving Main Path headroom.
    pub fn try_admit_to_lane(&mut self) -> usize {
        let Some(plan) = self.lane.plan.as_ref().filter(|p| p.enabled).cloned() else {
            return 0;
        };
        // Multi-long burst coalescing (both simultaneous and staggered >= 4 long prompts with no
        // active decoders and no waiting short prompts to protect): drain idle lane jobs into
        // `running` and keep the burst on the 80-SM Main Path instead of splitting 4+4 across
        // Main Path and the Restricted Lane. Small long arrivals (`1..3`), any waiting short
        // prompt, or any active decode sequence still offload immediately (Mini-PD).
        if self.lane.jobs.iter().all(|j| j.computed_tokens == 0)
            && self.is_long_burst_coalesce_ready(plan.min_prompt_tokens)
        {
            self.coalesce_lane_burst_to_main();
            return 0;
        }
        if !self.pending_hicache_prefetch.is_empty()
            || self.lane.jobs.len() >= plan.max_concurrent_jobs
            || self.has_held_ready_lane_job()
        {
            return 0;
        }
        self.sync_hybrid_evictions();
        let (bs, prefill_chunk) = (self.kv_pool.block_size().max(1), self.prefill_chunk);
        let (mut admitted, mut idx) = (0usize, 0usize);

        while idx < self.waiting.len() && self.lane.jobs.len() < plan.max_concurrent_jobs {
            let short_blocks = if self.running.is_empty() {
                self.waiting
                    .iter()
                    .filter(|w| w.req.prompt_tokens.len() < plan.min_prompt_tokens)
                    .map(|w| w.req.prompt_tokens.len().min(prefill_chunk).div_ceil(bs))
                    .min()
            } else {
                None
            };
            let slot_headroom = usize::from(short_blocks.is_some());
            if self.running.len() + self.lane.jobs.len() + slot_headroom >= self.max_concurrency
                || self.free_gdn_slots.len() <= slot_headroom
            {
                break;
            }
            let headroom_blocks = short_blocks.unwrap_or(self.running.len());
            let w = &self.waiting[idx];
            let req = &w.req;
            let eligible = !self.is_waiting_on_prefix_leader(w)
                && !req.cancel.is_cancelled()
                && !req.tx.is_closed()
                && req.sampling.max_tokens > 0
                && req.vision_images.is_empty()
                && req.mrope_positions.is_none()
                && req.lora_adapter.as_ref().is_none_or(|a| a.slot_id() < 0)
                && self.lane_prefix_fits(req, &plan, headroom_blocks);
            if !eligible {
                idx += 1;
                continue;
            }

            let Some(entry) = self.waiting.remove(idx) else {
                break;
            };
            let seq_id = entry.req.id;
            let prompt_len = entry.req.prompt_tokens.len();
            let pfx = match self.register_admitted_prefix(
                seq_id,
                &entry.req.prompt_tokens,
                &entry.req.vision_images,
                entry.req.lora_hash(),
            ) {
                Ok(p) => p,
                Err(e) => {
                    warn!(seq_id, error = %e, "Prefill Lane failed to register KV prefix");
                    self.waiting.insert(idx, entry);
                    idx += 1;
                    continue;
                }
            };
            let need_tokens = prompt_len.saturating_sub(pfx.cached_tokens);
            if pfx.cached_tokens >= prompt_len - 1
                || self
                    .ensure_kv_slots(seq_id, pfx.cached_tokens, need_tokens)
                    .is_err()
            {
                self.rollback_lane_prefix(seq_id, pfx.pending_gdn_restore);
                self.waiting.insert(idx, entry);
                idx += 1;
                continue;
            }
            let Some(gdn_slot) = self.free_gdn_slots.pop_front() else {
                self.rollback_lane_prefix(seq_id, pfx.pending_gdn_restore);
                self.waiting.insert(idx, entry);
                break;
            };
            let mtp_slot = if self.mtp_steps > 0 && !Self::supports_spec_request(&entry.req) {
                -1
            } else {
                self.alloc_mtp_slot()
            };
            self.record_queue_wait_ms(entry.enqueued_at.elapsed().as_secs_f64() * 1000.0);
            self.detok_states.entry(seq_id).or_insert_with(|| {
                SeqDetokState::new(
                    prompt_len,
                    pfx.cached_tokens,
                    entry.req.sampling.stop_strings.clone(),
                    entry.req.tx.clone(),
                )
            });
            // On Hybrid GDN models, stop the Prefill Lane at the final block-aligned replay
            // boundary `((prompt_len - 1) / bs) * bs` so the last lane chunk lands directly on
            // that checkpoint target (saving the full recurrent prefix snapshot while keeping
            // every lane chunk >= MIN_LANE_CHUNK_TOKENS), leaving only 1..=bs tail tokens for
            // Main Path handoff. Pure-attention models keep `prompt_len - 1`.
            let replay_end = ((prompt_len - 1) / bs) * bs;
            let target_lane_tokens =
                if self.hybrid_cache.is_some() && replay_end > pfx.cached_tokens {
                    replay_end
                } else {
                    prompt_len - 1
                };
            let restored_prefix_hash = pfx.pending_gdn_restore.map(|(_, h)| h);
            self.lane.jobs.push(LaneJob {
                req: entry.req,
                gdn_slot,
                mtp_slot,
                needs_gdn_reset: pfx.needs_gdn_reset,
                pending_gdn_restore: pfx.pending_gdn_restore,
                restored_prefix_hash,
                in_flight_pin_hash: None,
                in_flight_gdn_save: None,
                checkpoint_targets: pfx.checkpoint_targets,
                periodic_checkpoints: pfx.periodic_checkpoints,
                split_checkpoints: pfx.split_checkpoints,
                computed_tokens: pfx.cached_tokens,
                target_lane_tokens,
                preempted_generated_tokens: entry.preempted_generated_tokens,
                in_flight: false,
            });
            admitted += 1;
        }
        admitted
    }

    /// Picks the next idle `LaneJob` in round-robin order and slices one chunk sized for `tier`,
    /// always stopping at `prompt_len - 1` (leaving the final 1 token for Main Path handoff).
    pub fn next_lane_chunk(&mut self, tier: PrefillLaneTier) -> Option<LaneChunkTask> {
        let chunk_budget = self
            .lane
            .plan
            .as_ref()
            .filter(|p| p.enabled)?
            .chunk_size_for_tier(tier)
            .max(1);
        let bs = self.kv_pool.block_size().max(1);
        let (chosen_idx, seq_id, start, end, slots) = loop {
            let chosen_idx = self.pick_next_lane_job_idx()?;

            let (seq_id, start, end) = {
                let j = &self.lane.jobs[chosen_idx];
                let start = j.computed_tokens;
                // Balance the penultimate lane chunk when a tiny tail (`< 129` tokens) would
                // remain, keeping every production lane chunk `>= 129` tokens (away from
                // decode-only global `__device__` BSS kernels and aligned to 4/block_size for
                // TP4 SP-HC & checkpoints).
                const MIN_LANE_CHUNK_TOKENS: usize = 129;
                let mut cap = j.target_lane_tokens;
                if let Some(ref hc) = self.hybrid_cache {
                    for &target in &j.checkpoint_targets {
                        if target <= start
                            || target > j.target_lane_tokens
                            || !target.is_multiple_of(bs)
                        {
                            continue;
                        }
                        if target < j.target_lane_tokens
                            && chunk_budget >= 256
                            && (target - start < MIN_LANE_CHUNK_TOKENS
                                || j.target_lane_tokens - target < MIN_LANE_CHUNK_TOKENS)
                        {
                            continue;
                        }
                        if let Some(h) = last_block_hash_for_prefix(
                            &j.req.prompt_tokens[..target],
                            &j.req.vision_images,
                            j.req.lora_hash(),
                            bs,
                        ) && !hc.contains(h)
                        {
                            cap = target;
                            break;
                        }
                    }
                }
                let rem = cap - start;
                let align = if self.hybrid_cache.is_some() && cap.is_multiple_of(bs) {
                    bs.max(4)
                } else {
                    4
                };
                let chunk = if chunk_budget >= 256
                    && rem > chunk_budget
                    && rem - chunk_budget < MIN_LANE_CHUNK_TOKENS
                {
                    (rem / 2).next_multiple_of(align).min(chunk_budget)
                } else {
                    rem.min(chunk_budget)
                };
                (j.req.id, start, start + chunk)
            };
            let chunk_len = end - start;
            match self.ensure_kv_slots(seq_id, start, chunk_len) {
                Ok(slots) => break (chosen_idx, seq_id, start, end, slots),
                Err(e) => {
                    warn!(
                        seq_id,
                        start,
                        chunk_len,
                        error = %e,
                        "Prefill Lane failed to ensure KV slots; requeuing job onto Main Path"
                    );
                    let job = self.remove_lane_job_at(chosen_idx);
                    self.requeue_lane_job_to_waiting(job);
                }
            }
        };
        let chunk_len = end - start;
        let full_bt = self.kv_pool.block_table(seq_id).unwrap_or(&[]);
        let bt = full_bt[..end.div_ceil(bs).max(1).min(full_bt.len())].to_vec();
        let max_blocks = bt.len().max(1) as i32;

        let mut save_gdn_copies = Vec::new();
        let mut planned_gdn_save = None;
        if end > 0 && end.is_multiple_of(bs) && self.hybrid_cache.is_some() {
            let (should_save, src_gdn_slot, boundary_hash, tier) = {
                let j = &self.lane.jobs[chosen_idx];
                let hit_target = j.checkpoint_targets.binary_search(&end).is_ok();
                let tier = if j.periodic_checkpoints.binary_search(&end).is_ok() {
                    CheckpointTier::Periodic
                } else {
                    CheckpointTier::Endpoint
                };
                let hash = if hit_target {
                    last_block_hash_for_prefix(
                        &j.req.prompt_tokens[..end],
                        &j.req.vision_images,
                        j.req.lora_hash(),
                        bs,
                    )
                } else {
                    None
                };
                (hit_target, j.gdn_slot, hash, tier)
            };
            if should_save && let Some(bh) = boundary_hash {
                let already_in_flight = self
                    .lane
                    .jobs
                    .iter()
                    .any(|j| j.in_flight_gdn_save.is_some_and(|(_, _, h, _)| h == bh));
                if !already_in_flight && let Some(ref mut hc) = self.hybrid_cache {
                    if hc.contains(bh) {
                        hc.touch(bh);
                    } else if let Some(dst_prefix_slot) = hc.alloc_checkpoint_slot_with_tier(tier) {
                        save_gdn_copies.push((src_gdn_slot, dst_prefix_slot));
                        planned_gdn_save = Some((end, dst_prefix_slot, bh, tier));
                    }
                }
                self.sync_state_unit_evictions(false);
            }
        }

        let job = &mut self.lane.jobs[chosen_idx];
        let (mut restore_gdn_copies, mut reset_state_slots) = (Vec::new(), Vec::new());
        if let Some((src_prefix_slot, pin_hash)) = job.pending_gdn_restore.take() {
            restore_gdn_copies.push((src_prefix_slot, job.gdn_slot));
            job.in_flight_pin_hash = Some(pin_hash);
            job.needs_gdn_reset = false;
        } else if job.needs_gdn_reset {
            reset_state_slots.push(job.gdn_slot);
            job.needs_gdn_reset = false;
        }
        job.in_flight_gdn_save = planned_gdn_save;
        let engram_prefix_seeds = if start > 0 {
            let p = &job.req.prompt_tokens;
            vec![std::array::from_fn(|k| {
                start.checked_sub(3 - k).map_or(-1, |idx| p[idx])
            })]
        } else {
            Vec::new()
        };
        let step = StepInput {
            token_ids: job.req.prompt_tokens[start..end].to_vec(),
            positions: (start..end).map(|p| p as i32).collect(),
            slot_mapping: slots,
            block_table: bt,
            max_blocks_per_seq: max_blocks,
            seq_lens: vec![end as i32],
            query_start_loc: vec![0, chunk_len as i32],
            state_slots: vec![job.gdn_slot],
            reset_state_slots,
            logit_token_indices: Vec::new(),
            num_seqs: 1,
            num_tokens: chunk_len as i32,
            max_q_len: chunk_len as i32,
            max_kv_len: end as i32,
            is_pure_decode: false,
            mtp_shifted_tokens: job.req.prompt_tokens[start + 1..end + 1].to_vec(),
            mtp_seq_slots: vec![job.mtp_slot],
            mtp_produces_output: vec![false],
            engram_prefix_seeds,
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
            lora_adapter_ids: Vec::new(),
        };
        job.in_flight = true;
        Some(LaneChunkTask {
            req_id: seq_id,
            next_computed_tokens: end,
            input: PrefillLaneChunkInput {
                step,
                restore_gdn_copies,
                save_gdn_copies,
            },
        })
    }

    /// Commits a synced lane chunk, registering completed KV prefix blocks and any post-forward
    /// GDN checkpoint snapshot, aborting immediately (recycling snapshot slots) if cancelled, or
    /// promoting into `running` once `[0 .. target_lane_tokens)` finish.
    pub fn complete_lane_chunk(&mut self, req_id: u64, next_computed_tokens: usize) -> bool {
        let Some(pos) = self.lane.jobs.iter().position(|j| j.req.id == req_id) else {
            return false;
        };
        let delta = next_computed_tokens.saturating_sub(self.lane.jobs[pos].computed_tokens);
        self.lane.chunks_completed = self.lane.chunks_completed.saturating_add(1);
        self.lane.tokens_prefilled = self.lane.tokens_prefilled.saturating_add(delta as u64);
        if let Some(pin_hash) = self.lane.jobs[pos].in_flight_pin_hash.take() {
            self.unpin_hybrid_hash(pin_hash);
        }
        let pending_gdn_save = self.lane.jobs[pos].in_flight_gdn_save.take();
        self.lane.jobs[pos].computed_tokens = next_computed_tokens;
        self.lane.jobs[pos].in_flight = false;

        if self.lane.jobs[pos].req.cancel.is_cancelled() || self.lane.jobs[pos].req.tx.is_closed() {
            if let Some((_, dst_prefix_slot, _, _)) = pending_gdn_save
                && let Some(ref mut hc) = self.hybrid_cache
            {
                hc.recycle_gdn_slot(dst_prefix_slot);
            }
            self.abort_lane_job_at(pos);
            return false;
        }

        // Pure-attention models seal every completed full KV block immediately. Hybrid GDN models
        // ONLY commit KV blocks up to an actually planned GDN checkpoint so uncheckpointed chunks
        // never leave dangling RadixCache leaves if cancelled or before reaching a checkpoint.
        if self.hybrid_cache.is_none() {
            commit_kv_prefix(
                &mut self.kv_pool,
                req_id,
                &self.lane.jobs[pos].req.prompt_tokens,
                next_computed_tokens,
                &self.lane.jobs[pos].req.vision_images,
            );
        } else if let Some((token_count, dst_prefix_slot, boundary_hash, tier)) = pending_gdn_save {
            commit_kv_prefix(
                &mut self.kv_pool,
                req_id,
                &self.lane.jobs[pos].req.prompt_tokens,
                token_count,
                &self.lane.jobs[pos].req.vision_images,
            );
            let (splits, targets, parent_hash) = {
                let job = &self.lane.jobs[pos];
                (
                    job.split_checkpoints.clone(),
                    job.checkpoint_targets.clone(),
                    job.restored_prefix_hash,
                )
            };
            self.commit_lane_gdn_checkpoint(
                boundary_hash,
                token_count,
                dst_prefix_slot,
                tier,
                &splits,
                &targets,
                parent_hash,
            );
        }

        let reached_target =
            self.lane.jobs[pos].computed_tokens >= self.lane.jobs[pos].target_lane_tokens;
        let coalesce_burst = !reached_target
            && (!self.running.is_empty()
                || self.lane.jobs[pos].target_lane_tokens > self.prefill_chunk)
            && self.lane.jobs[pos].computed_tokens < self.lane.jobs[pos].req.prompt_tokens.len()
            && self
                .lane
                .plan
                .as_ref()
                .is_some_and(|p| self.is_long_burst_coalesce_ready(p.min_prompt_tokens));
        if !reached_target && !coalesce_burst {
            return false;
        }
        if reached_target && self.should_hold_ready_lane_wave(pos) {
            return false;
        }
        let job = self.remove_lane_job_at(pos);
        self.promote_lane_job_to_running(job);
        self.promote_all_ready_lane_jobs();
        if coalesce_burst {
            self.coalesce_lane_burst_to_main();
        }
        true
    }

    /// Cancels and frees KV/GDN/MTP slots for all non-in-flight cancelled or disconnected lane jobs.
    pub fn cancel_idle_lane_jobs(&mut self) -> usize {
        let (mut cancelled, mut idx) = (0usize, 0usize);
        while idx < self.lane.jobs.len() {
            let j = &self.lane.jobs[idx];
            if !j.in_flight && (j.req.cancel.is_cancelled() || j.req.tx.is_closed()) {
                self.abort_lane_job_at(idx);
                cancelled += 1;
            } else {
                idx += 1;
            }
        }
        cancelled
    }
}

#[cfg(test)]
#[path = "lane_tests.rs"]
mod tests;
