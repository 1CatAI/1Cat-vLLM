// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Request Enqueue Validation, LPM Admission, Cancellation & Temp Embed Allocation.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{Result, bail};
use tracing::warn;

use crate::request::{FinishReason, GenerateRequest, TokenOutput};

use super::detokenizer::SeqDetokState;
use super::{ActiveSequence, ContinuousScheduler, TempEmbedAlloc, WaitingRequest};

impl ContinuousScheduler {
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
    /// Warm prefixes return `false` immediately (zero wait); disabled prefix reuse or prompts
    /// `<= block_size` also return `false`.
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

    /// When a co-prefill leader (`removed_id`) is cancelled, finished, or rejected, promotes the
    /// first surviving waiting sibling (`prefix_leader_id = None`) and retargets all remaining
    /// surviving siblings to `Some(new_leader_id)` (zero deadlock, zero duplicate cold prefill).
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
    /// the coordinator exits abnormally or shuts down, releasing all KV/GDN/MTP slots and closing
    /// every request channel without fabricating a normal `FinishReason::Stop`.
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
        self.detok_states.clear();
        aborted
    }

    /// Defensive deadlock breaker: if the engine is completely idle (`running` empty) yet
    /// `waiting` contains request(s) that cannot be admitted, rejects the blocking head-of-line
    /// request(s) with `FinishReason::Length` until the queue is empty or admittable again.
    pub fn reject_unadmittable_waiting(&mut self) -> usize {
        if !self.running.is_empty() || self.has_active_lane_jobs() || self.waiting.is_empty() {
            return 0;
        }
        if !self.free_gdn_slots.is_empty() && self.select_next_waiting_idx().is_some() {
            return 0;
        }
        let mut rejected = 0usize;
        while !self.waiting.is_empty() {
            let victim_idx = self
                .waiting
                .iter()
                .enumerate()
                .filter(|(_, w)| w.wait_steps >= self.lpm_max_wait_steps)
                .min_by_key(|(_, w)| w.enqueued_at_cycle)
                .map_or(0, |(idx, _)| idx);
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

        // 2. SGLang LPM priority admission with anti-starvation aging.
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
            let chosen_is_long = entry.req.prompt_tokens.len() > super::SJF_SHORT_PROMPT_TOKENS;
            let wait_ms = entry.enqueued_at.elapsed().as_secs_f64() * 1000.0;
            self.record_queue_wait_ms(wait_ms);
            admitted_any = true;

            // Age every older waiting request bypassed by a newer higher-LPM request, and flag
            // waiting short prompts whenever a long prompt (> 256 tokens) is admitted.
            // Sibling followers intentionally gated on a co-prefill leader do not age.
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
                if chosen_is_long && w.req.prompt_tokens.len() <= super::SJF_SHORT_PROMPT_TOKENS {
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
                kv_len: plan.cached_tokens,
                mtp_ready: false,
                generated_tokens: entry.preempted_generated_tokens,
                all_tokens,
                penalty_counts,
            });
        }

        // 3. When running slots are saturated (no admission occurred), age waiting requests once
        //    per scheduling step so waiting requests still progress toward starvation protection.
        //    Sibling followers intentionally gated on a co-prefill leader do not age.
        if !admitted_any {
            for idx in 0..self.waiting.len() {
                if self.is_waiting_on_prefix_leader(&self.waiting[idx]) {
                    continue;
                }
                self.waiting[idx].wait_steps = self.waiting[idx].wait_steps.saturating_add(1);
            }
        }
    }
}

#[cfg(test)]
#[path = "prefix_share_tests.rs"]
mod prefix_share_tests;
