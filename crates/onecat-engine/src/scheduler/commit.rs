// SPDX-License-Identifier: Apache-2.0
// onecat-loc-exempt: Cohesive standard, Jump-Forward, PP-Spec, and MTP/DFlash2 step commit & ITL telemetry
// 1Cat-vLLM 2.3.1 — Fast Integer Commit, Overlapped Detok Flush, PP Spec & MTP/DFlash2 Commit Paths.

use std::sync::Arc;
use std::time::Instant;

use onecat_models::{CANCEL_PACER_MIN_TOKENS, MtpRoundInput, MtpSyncInput};
use tracing::warn;

use crate::request::{
    FinishReason, GenerateRequest, TokenLogprobInfo, TokenMaskProvider, TokenOutput,
};
use crate::tokenizer::TokenizerDecode;

use super::detokenizer::{DeferredToken, emit_deferred_token};
use super::{
    ContinuousScheduler, PenaltyHistoryCsr, ScheduledMtpRound, ScheduledSeqMeta, ScheduledStep,
    StepCommitStats,
};

impl ContinuousScheduler {
    pub(super) fn build_penalty_csr_for_seqs(
        &self,
        seqs: &[ScheduledSeqMeta],
    ) -> Option<Arc<PenaltyHistoryCsr>> {
        let any_pen = seqs.iter().any(|s| {
            s.produces_output
                && ((s.sampling.repetition_penalty != 1.0 && s.sampling.repetition_penalty > 0.0)
                    || s.sampling.presence_penalty != 0.0
                    || s.sampling.frequency_penalty != 0.0)
        });
        if !any_pen {
            return None;
        }
        let mut offsets = Vec::with_capacity(seqs.len() + 1);
        let mut ids = Vec::new();
        let mut counts = Vec::new();
        offsets.push(0);
        for meta in seqs {
            if meta.produces_output
                && let Some(seq) = self.running.iter().find(|s| s.req.id == meta.seq_id)
            {
                for (&tok, &cnt) in &seq.penalty_counts {
                    ids.push(tok);
                    counts.push(cnt);
                }
            }
            offsets.push(ids.len() as i32);
        }
        Some(Arc::new(PenaltyHistoryCsr {
            offsets,
            ids,
            counts,
        }))
    }

    /// Returns a warm `MtpRoundInput::block_table` heap allocation to the KV pool for reuse.
    #[inline]
    pub fn recycle_mtp_block_table(&mut self, buf: Vec<i32>) {
        self.kv_pool.recycle_block_table(buf);
    }

    pub(super) fn build_mtp_round(
        &mut self,
        rows: &[usize],
        k: usize,
    ) -> Option<ScheduledMtpRound> {
        let num_seqs = rows.len();
        let k1 = k + 1;

        let mut last_accepted_tokens = Vec::with_capacity(num_seqs);
        let mut base_kv_lens = Vec::with_capacity(num_seqs);
        let mut rope_pos_deltas = Vec::new();
        let mut verify_slot_mapping = Vec::with_capacity(num_seqs * k1);
        let mut state_slots = Vec::with_capacity(num_seqs);
        let mut out_state_slots = Vec::with_capacity(num_seqs * k1);
        let mut mtp_seq_slots = Vec::with_capacity(num_seqs);
        let mut seq_ids = Vec::with_capacity(num_seqs);
        let mut old_gdn_slots = Vec::with_capacity(num_seqs);
        let mut max_kv_len = 0i32;
        let mut max_blocks = 1usize;
        let mut has_stop_strings = false;
        let mut token_masks: Vec<Option<(Arc<dyn TokenMaskProvider>, String)>> = Vec::new();
        let mut all_pure_greedy = true;
        let mut any_penalties = false;

        for (row_i, &idx) in rows.iter().enumerate() {
            let seq_id = self.running[idx].req.id;
            let base_len = self.running[idx].kv_len;
            if self
                .kv_pool
                .ensure_slots_into(seq_id, base_len, k1, &mut verify_slot_mapping)
                .is_err()
            {
                for s in out_state_slots {
                    self.free_gdn_slots.push_back(s);
                }
                return None;
            }
            if !self.kv_pool.last_evicted_hashes().is_empty() {
                self.sync_hybrid_evictions();
            }
            for _ in 0..k1 {
                let Some(slot) = self.free_gdn_slots.pop_front() else {
                    for s in out_state_slots {
                        self.free_gdn_slots.push_back(s);
                    }
                    return None;
                };
                out_state_slots.push(slot);
            }

            let seq = &self.running[idx];
            if !seq.req.sampling.stop_strings.is_empty() {
                has_stop_strings = true;
            }
            if let Some(ref mask) = seq.req.token_mask {
                all_pure_greedy = false;
                has_stop_strings = true;
                if token_masks.is_empty() {
                    token_masks.reserve(num_seqs);
                    token_masks.resize_with(row_i, || None);
                }
                let prefix = self
                    .detok_states
                    .get(&seq_id)
                    .map(|d| d.decoded_text.clone())
                    .unwrap_or_default();
                token_masks.push(Some((Arc::clone(mask), prefix)));
            } else if !token_masks.is_empty() {
                token_masks.push(None);
            }
            if !seq.req.sampling.is_pure_greedy() {
                all_pure_greedy = false;
            }
            if (seq.req.sampling.repetition_penalty != 1.0
                && seq.req.sampling.repetition_penalty > 0.0)
                || seq.req.sampling.presence_penalty != 0.0
                || seq.req.sampling.frequency_penalty != 0.0
            {
                any_penalties = true;
            }
            let last_tok = *seq
                .generated_tokens
                .last()
                .unwrap_or(seq.req.prompt_tokens.last().unwrap_or(&0));

            last_accepted_tokens.push(last_tok);
            base_kv_lens.push(base_len as i32);
            let delta = seq.req.mrope_position_delta;
            if delta != 0 {
                if rope_pos_deltas.is_empty() {
                    rope_pos_deltas.reserve(num_seqs);
                    rope_pos_deltas.resize(row_i, 0);
                }
                rope_pos_deltas.push(delta);
            } else if !rope_pos_deltas.is_empty() {
                rope_pos_deltas.push(0);
            }
            state_slots.push(seq.gdn_slot);
            old_gdn_slots.push(seq.gdn_slot);
            mtp_seq_slots.push(seq.mtp_slot);
            seq_ids.push(seq_id);
            max_kv_len = max_kv_len.max((base_len + k1) as i32);

            if let Some(bt) = self.kv_pool.block_table(seq_id) {
                max_blocks = max_blocks.max(bt.len());
            }
        }

        let penalty_csr = if any_penalties {
            let mut offsets = Vec::with_capacity(num_seqs + 1);
            let mut ids = Vec::new();
            let mut counts = Vec::new();
            offsets.push(0);
            for &idx in rows {
                let seq = &self.running[idx];
                for (&tok, &cnt) in &seq.penalty_counts {
                    ids.push(tok);
                    counts.push(cnt);
                }
                offsets.push(ids.len() as i32);
            }
            Some(Arc::new(PenaltyHistoryCsr {
                offsets,
                ids,
                counts,
            }))
        } else {
            None
        };

        let mut block_table = self.kv_pool.take_recycled_block_table();
        block_table.clear();
        if num_seqs == 1 {
            match self.kv_pool.block_table(seq_ids[0]) {
                Some(bt) if !bt.is_empty() => block_table.extend_from_slice(bt),
                _ => block_table.resize(max_blocks, -1i32),
            }
        } else {
            block_table.resize(num_seqs * max_blocks, -1i32);
            for (row, &seq_id) in seq_ids.iter().enumerate() {
                if let Some(bt) = self.kv_pool.block_table(seq_id) {
                    block_table[row * max_blocks..row * max_blocks + bt.len()].copy_from_slice(bt);
                }
            }
        }
        let hicache_evict_ops = self.kv_pool.take_evict_ops();
        let hicache_prefetch_ops = std::mem::take(&mut self.pending_hicache_prefetch);
        let (sampling, seeds) = if all_pure_greedy {
            (Vec::new(), Vec::new())
        } else {
            let samp = rows
                .iter()
                .map(|&idx| self.running[idx].req.sampling.clone())
                .collect();
            let sds = rows
                .iter()
                .map(|&idx| {
                    let seq = &self.running[idx];
                    crate::engine::sampler::derive_seq_seed(
                        seq.req.sampling.seed,
                        seq.generated_tokens.len() as u64,
                    )
                })
                .collect();
            (samp, sds)
        };
        Some(ScheduledMtpRound {
            round: MtpRoundInput {
                num_seqs: num_seqs as i32,
                mtp_steps: k as i32,
                last_accepted_tokens,
                base_kv_lens,
                verify_slot_mapping,
                block_table,
                max_blocks_per_seq: max_blocks as i32,
                max_kv_len,
                state_slots,
                out_state_slots,
                mtp_seq_slots,
                materialize_logits: !all_pure_greedy,
                sampled_topk_only: !all_pure_greedy
                    && token_masks.iter().all(Option::is_none)
                    && sampling.iter().all(|s| s.candidate_rank().is_some()),
                rope_pos_deltas,
                external_drafts: Vec::new(),
                draft_sampling: Vec::new(),
            },
            seq_ids,
            old_gdn_slots,
            has_stop_strings,
            sampling,
            penalty_csr,
            token_masks,
            seeds,
            all_pure_greedy,
            released_gdn_slots: self.take_released_gdn_slots(),
            hicache_evict_ops,
            hicache_prefetch_ops,
            suffix_round: false,
        })
    }

    /// Cleanly rolls back a prefill step that cooperatively aborted mid-layer because every
    /// scheduled sequence was cancelled.
    pub fn commit_aborted_step(&mut self, scheduled: &ScheduledStep) -> Vec<u64> {
        if !scheduled.hicache_prefetch_ops.is_empty() {
            self.kv_pool
                .unpin_hicache_prefetch_ops(&scheduled.hicache_prefetch_ops);
        }
        for &pin_hash in &scheduled.pinned_restore_hashes {
            self.unpin_hybrid_hash(pin_hash);
        }
        if let Some(ref mut hc) = self.hybrid_cache {
            for &(_, _, dst_prefix_slot, _, _) in &scheduled.pending_gdn_saves {
                hc.recycle_gdn_slot(dst_prefix_slot);
            }
        }
        let aborted_ids: Vec<u64> = scheduled.seqs.iter().map(|s| s.seq_id).collect();
        for &id in &aborted_ids {
            self.detok_states.remove(&id);
        }
        self.free_finished_seqs(&aborted_ids);
        aborted_ids
    }

    /// Returns `true` iff every sequence in `scheduled` has been cancelled or disconnected.
    pub fn all_step_seqs_cancelled(&self, scheduled: &ScheduledStep) -> bool {
        scheduled.seqs.iter().all(|meta| {
            meta.cancel.is_cancelled()
                || self
                    .running
                    .iter()
                    .find(|s| s.req.id == meta.seq_id)
                    .is_none_or(|s| s.req.cancel.is_cancelled() || s.req.tx.is_closed())
        })
    }

    /// Classifies live waiting requests (in `self.waiting` and `incoming`) relative to an in-flight
    /// prefill `scheduled` step, returning `(has_reusable_target, has_adopter, has_unrelated)`.
    pub fn classify_inflight_prefill_waiters(
        &self,
        scheduled: &ScheduledStep,
        incoming: &[GenerateRequest],
    ) -> (bool, bool, bool) {
        let bs = self.kv_pool.block_size();
        let has_hybrid = self.hybrid_cache.is_some();
        let min_adopt_tokens = (CANCEL_PACER_MIN_TOKENS as usize) / 2;

        let mut targets: Vec<(usize, usize, usize, Option<usize>)> = Vec::new();
        if self.allow_prefix_reuse && !scheduled.input.is_pure_decode && bs > 0 {
            for meta in &scheduled.seqs {
                let Some(idx) = self.running.iter().position(|s| s.req.id == meta.seq_id) else {
                    continue;
                };
                let active = &self.running[idx];
                let start = active.prompt_processed;
                let end = active.kv_len;
                let committed_end = (end / bs) * bs;
                if committed_end <= start {
                    continue;
                }
                let planned_cp = if has_hybrid {
                    let cp = scheduled
                        .pending_gdn_saves
                        .iter()
                        .filter(|&&(sid, tc, _, _, _)| {
                            sid == meta.seq_id && tc > start && tc <= end
                        })
                        .map(|&(_, tc, _, _, _)| tc)
                        .max();
                    if cp.is_none() {
                        continue;
                    }
                    cp
                } else {
                    None
                };
                targets.push((idx, start, committed_end, planned_cp));
            }
        }

        let has_reusable = !targets.is_empty();
        let mut has_adopter = false;
        let mut has_unrelated = false;

        let check_candidate =
            |cand: &GenerateRequest, has_adopter: &mut bool, has_unrelated: &mut bool| {
                if cand.cancel.is_cancelled() || cand.tx.is_closed() {
                    return;
                }
                let cand_len = cand.prompt_tokens.len();
                let max_cand_reuse = if bs > 0 && cand_len > bs {
                    ((cand_len - 1) / bs) * bs
                } else {
                    0
                };
                let matched = targets
                    .iter()
                    .any(|&(idx, start, committed_end, planned_cp)| {
                        let active = &self.running[idx];
                        if cand.lora_hash() != active.req.lora_hash() {
                            return false;
                        }
                        let target_end = planned_cp.unwrap_or(committed_end);
                        let new_committed = target_end.saturating_sub(start);
                        let min_gain = (new_committed / 2)
                            .max(min_adopt_tokens)
                            .min(new_committed.saturating_sub(bs).max(bs));
                        if max_cand_reuse < start.saturating_add(min_gain) {
                            return false;
                        }
                        let active_end = target_end.min(active.req.prompt_tokens.len());
                        let common = super::vision_prefix::common_multimodal_prefix_len(
                            &active.req.prompt_tokens[..active_end],
                            &active.req.vision_images,
                            &cand.prompt_tokens,
                            &cand.vision_images,
                        );
                        let gained_end = if let Some(cp) = planned_cp {
                            if common >= cp && max_cand_reuse >= cp {
                                cp
                            } else {
                                0
                            }
                        } else {
                            (common.min(committed_end).min(max_cand_reuse) / bs) * bs
                        };
                        gained_end.saturating_sub(start) >= min_gain
                    });
                if matched {
                    *has_adopter = true;
                } else {
                    *has_unrelated = true;
                }
            };

        for w in &self.waiting {
            check_candidate(&w.req, &mut has_adopter, &mut has_unrelated);
        }
        for req in incoming {
            check_candidate(req, &mut has_adopter, &mut has_unrelated);
        }
        (has_reusable, has_adopter, has_unrelated)
    }

    pub(super) fn free_finished_seqs(&mut self, finished_ids: &[u64]) {
        for &fid in finished_ids {
            if let Some(pos) = self.running.iter().position(|s| s.req.id == fid) {
                let seq = self.running.remove(pos);
                let Some(seq) = self.try_hold_finished_prefill(seq) else {
                    continue;
                };
                if let Some((_, pin_hash)) = seq.pending_gdn_restore {
                    self.unpin_hybrid_hash(pin_hash);
                }
                self.release_gdn_slot(seq.gdn_slot);
                self.release_mtp_slot(seq.mtp_slot);
            } else {
                self.fail_pending_pd_hold(fid, "sequence finished without active state");
            }
            self.adaptive_spec.remove_seq(fid);
            self.kv_pool.free_sequence(fid);
            self.promote_prefix_leader_followers(fid);
        }
    }

    #[inline]
    pub(super) fn stage_token_for_seq(
        seq: &mut super::ActiveSequence,
        next_tok: i32,
        logprob_info: Option<TokenLogprobInfo>,
        eos_token_ids: &[i32],
        max_context: usize,
    ) -> DeferredToken {
        let is_eos = eos_token_ids.contains(&next_tok)
            || seq.req.sampling.stop_token_ids.contains(&next_tok);
        seq.generated_tokens.push(next_tok);
        seq.all_tokens.push(next_tok);
        if logprob_info.is_some() {
            seq.last_logprob = logprob_info.clone();
        }
        if next_tok >= 0 && seq.req.sampling.has_penalties_or_bias() {
            *seq.penalty_counts.entry(next_tok).or_insert(0) += 1;
        }
        let finish_reason = if is_eos {
            Some(FinishReason::Stop)
        } else if seq.generated_tokens.len() >= seq.req.sampling.max_tokens
            || seq.all_tokens.len() >= max_context
        {
            Some(FinishReason::Length)
        } else if seq.req.token_mask.is_none()
            && let Some((period, repeats)) =
                super::loop_guard::check_verbatim_loop(&seq.generated_tokens)
        {
            warn!(
                seq_id = seq.req.id,
                generated = seq.generated_tokens.len(),
                period,
                repeats,
                "degenerate verbatim repetition loop detected; stopping sequence cleanly"
            );
            Some(FinishReason::Length)
        } else {
            None
        };
        DeferredToken {
            seq_id: seq.req.id,
            token_id: next_tok,
            is_eos,
            finish_reason,
            completion_tokens: seq.generated_tokens.len(),
            logprob_info,
        }
    }

    /// Fast integer-only commit for a standard prefill/decode step (~2 us, zero detokenization).
    pub fn commit_step_fast(
        &mut self,
        scheduled: &ScheduledStep,
        sampled_tokens: &[i32],
    ) -> (StepCommitStats, Vec<DeferredToken>) {
        self.commit_step_fast_with_logprobs(scheduled, sampled_tokens, None)
    }

    /// Fast integer-only commit with optional per-sequence GPU logprob metadata.
    pub fn commit_step_fast_with_logprobs(
        &mut self,
        scheduled: &ScheduledStep,
        sampled_tokens: &[i32],
        logprobs: Option<&[Option<TokenLogprobInfo>]>,
    ) -> (StepCommitStats, Vec<DeferredToken>) {
        let mut stats = StepCommitStats::default();
        let mut finished_ids = Vec::new();
        let mut deferred = Vec::with_capacity(scheduled.seqs.len());
        let mtp_active = self.mtp_steps > 0;
        let hybrid_active = self.hybrid_cache.is_some();
        let max_ctx = self.max_context;
        let now = Instant::now();

        if !scheduled.hicache_prefetch_ops.is_empty() {
            self.kv_pool
                .unpin_hicache_prefetch_ops(&scheduled.hicache_prefetch_ops);
        }
        for &pin_hash in &scheduled.pinned_restore_hashes {
            self.unpin_hybrid_hash(pin_hash);
        }

        for (i, meta) in scheduled.seqs.iter().enumerate() {
            let Some(seq) = self.running.iter_mut().find(|s| s.req.id == meta.seq_id) else {
                continue;
            };

            if !meta.jump_forward_tokens.is_empty() {
                if let Some(prev) = seq.last_token_at {
                    self.policy
                        .observe_itl_ms(now.saturating_duration_since(prev).as_secs_f64() * 1000.0);
                }
                seq.last_token_at = Some(now);
                let jf_len = meta.jump_forward_tokens.len();
                let mut seq_finished = false;
                for (jf_idx, &ftok) in meta.jump_forward_tokens.iter().enumerate() {
                    stats.decode_tokens += 1;
                    let lp = if jf_idx + 1 == jf_len {
                        logprobs.and_then(|arr| arr.get(i).cloned().flatten())
                    } else {
                        None
                    };
                    let item =
                        Self::stage_token_for_seq(seq, ftok, lp, &self.eos_token_ids, max_ctx);
                    let done = item.finish_reason.is_some();
                    deferred.push(item);
                    if done {
                        seq_finished = true;
                        break;
                    }
                }
                if seq.req.sampling.stop_strings.is_empty() {
                    super::vision_prefix::commit_decode_kv_prefix(
                        &mut self.kv_pool,
                        hybrid_active,
                        seq,
                    );
                }
                if seq_finished {
                    finished_ids.push(seq.req.id);
                    stats.finished_seqs += 1;
                }
                continue;
            }

            if !scheduled.input.is_pure_decode {
                seq.prompt_processed += meta.chunk_tokens;
                stats.prefill_tokens += meta.chunk_tokens;
                super::vision_prefix::commit_prefill_kv_prefix(
                    &mut self.kv_pool,
                    hybrid_active,
                    seq,
                    &scheduled.pending_gdn_saves,
                );
                if seq.req.cancel.is_cancelled() || seq.req.tx.is_closed() {
                    self.detok_states.remove(&seq.req.id);
                    finished_ids.push(seq.req.id);
                    continue;
                }
                if meta.produces_output && mtp_active && seq.mtp_slot >= 0 {
                    seq.mtp_ready = true;
                }
            } else {
                stats.decode_tokens += 1;
            }

            if !meta.produces_output {
                continue;
            }

            if let Some(prev) = seq.last_token_at {
                self.policy
                    .observe_itl_ms(now.saturating_duration_since(prev).as_secs_f64() * 1000.0);
            }
            seq.last_token_at = Some(now);

            let next_tok = sampled_tokens[i];
            let lp = logprobs.and_then(|arr| arr.get(i).cloned().flatten());
            let item = Self::stage_token_for_seq(seq, next_tok, lp, &self.eos_token_ids, max_ctx);
            super::vision_prefix::commit_decode_kv_prefix(&mut self.kv_pool, hybrid_active, seq);

            if item.finish_reason.is_some() {
                finished_ids.push(seq.req.id);
                stats.finished_seqs += 1;
            }
            deferred.push(item);
        }

        self.commit_pending_gdn_saves(&scheduled.pending_gdn_saves);
        self.free_finished_seqs(&finished_ids);
        (stats, deferred)
    }

    /// Detokenizes and emits previously staged tokens to client SSE channels.
    pub fn flush_emissions<T: TokenizerDecode + ?Sized>(
        &mut self,
        emissions: Vec<DeferredToken>,
        tokenizer: &T,
    ) {
        for item in emissions {
            let finished = match self.detok_states.get_mut(&item.seq_id) {
                Some(detok) => emit_deferred_token(detok, &item, tokenizer),
                None => false,
            };
            if finished {
                self.detok_states.remove(&item.seq_id);
            }
        }
    }

    /// Commits sampled tokens synchronously and frees finished sequences.
    pub fn commit_step<T: TokenizerDecode + ?Sized>(
        &mut self,
        scheduled: &ScheduledStep,
        sampled_tokens: &[i32],
        tokenizer: &T,
    ) -> StepCommitStats {
        self.commit_step_with_logprobs(scheduled, sampled_tokens, None, tokenizer)
    }

    /// Synchronous standard commit with optional per-sequence GPU logprob metadata.
    pub fn commit_step_with_logprobs<T: TokenizerDecode + ?Sized>(
        &mut self,
        scheduled: &ScheduledStep,
        sampled_tokens: &[i32],
        logprobs: Option<&[Option<TokenLogprobInfo>]>,
        tokenizer: &T,
    ) -> StepCommitStats {
        let (mut stats, deferred) =
            self.commit_step_fast_with_logprobs(scheduled, sampled_tokens, logprobs);
        let mut stop_string_finished = Vec::new();
        for item in deferred {
            let finished = match self.detok_states.get_mut(&item.seq_id) {
                Some(detok) => emit_deferred_token(detok, &item, tokenizer),
                None => false,
            };
            if finished {
                self.detok_states.remove(&item.seq_id);
                if item.finish_reason.is_none()
                    && self.running.iter().any(|s| s.req.id == item.seq_id)
                {
                    stop_string_finished.push(item.seq_id);
                    stats.finished_seqs += 1;
                }
            }
        }
        if !stop_string_finished.is_empty() {
            self.free_finished_seqs(&stop_string_finished);
        }
        stats
    }

    /// Commits synchronized multi-token speculative outputs (e.g. PP4 DSpark5 returning 1..=6
    /// accepted tokens per sequence in one batched round).
    pub fn commit_pp_spec_step<T: TokenizerDecode + ?Sized>(
        &mut self,
        scheduled: &ScheduledStep,
        accepted_per_seq: &[Vec<i32>],
        logprobs: Option<&[Option<TokenLogprobInfo>]>,
        is_dspark_round: bool,
        tokenizer: &T,
    ) -> StepCommitStats {
        let mut stats = StepCommitStats::default();
        let mut finished_ids = Vec::new();
        let max_ctx = self.max_context;
        let now = Instant::now();

        if !scheduled.hicache_prefetch_ops.is_empty() {
            self.kv_pool
                .unpin_hicache_prefetch_ops(&scheduled.hicache_prefetch_ops);
        }

        for (i, meta) in scheduled.seqs.iter().enumerate() {
            let Some(idx) = self.running.iter().position(|s| s.req.id == meta.seq_id) else {
                continue;
            };
            let toks = &accepted_per_seq[i];
            if toks.is_empty() {
                continue;
            }
            if let Some(prev) = self.running[idx].last_token_at {
                self.policy
                    .observe_itl_ms(now.saturating_duration_since(prev).as_secs_f64() * 1000.0);
            }
            self.running[idx].last_token_at = Some(now);

            let k_pp = self.mtp_steps;
            let j_pp = toks.len().saturating_sub(1).min(k_pp);
            if is_dspark_round {
                stats.mtp_rounds += 1;
                stats.mtp_draft_proposed += k_pp;
                stats.mtp_draft_accepted += j_pp;
                stats.mtp_verified_tokens += toks.len();
            }

            let (mut emitted, mut finished) = (0usize, false);
            if let Some(detok) = self.detok_states.get_mut(&meta.seq_id) {
                let seq = &mut self.running[idx];
                for (tj, &tok) in toks.iter().enumerate() {
                    emitted += 1;
                    stats.decode_tokens += 1;
                    let lp = (tj == 0)
                        .then(|| logprobs.and_then(|v| v.get(i)).cloned().flatten())
                        .flatten();
                    let item =
                        Self::stage_token_for_seq(seq, tok, lp, &self.eos_token_ids, max_ctx);
                    if emit_deferred_token(detok, &item, tokenizer) {
                        finished = true;
                        break;
                    }
                }
            }
            if is_dspark_round {
                stats.mtp_accepted_tokens += emitted;
                stats.mtp_draft_delivered += emitted.min(j_pp);
            }

            if finished {
                super::vision_prefix::commit_decode_kv_prefix(
                    &mut self.kv_pool,
                    self.hybrid_cache.is_some(),
                    &self.running[idx],
                );
                self.detok_states.remove(&meta.seq_id);
                finished_ids.push(meta.seq_id);
                stats.finished_seqs += 1;
            } else {
                let seq_id = meta.seq_id;
                if emitted > 1 {
                    let base_pos = self.running[idx].kv_len;
                    let extra = emitted - 1;
                    let alloc_ok = if self.ensure_kv_slots(seq_id, base_pos, extra).is_ok() {
                        true
                    } else {
                        if !finished_ids.is_empty() {
                            self.free_finished_seqs(&finished_ids);
                            finished_ids.clear();
                        }
                        self.ensure_kv_slots(seq_id, base_pos, extra).is_ok()
                    };
                    if alloc_ok {
                        if let Some(seq) = self.running.iter_mut().find(|s| s.req.id == seq_id) {
                            seq.kv_len += extra;
                        }
                    } else {
                        let bs = self.kv_pool.block_size().max(1);
                        let fits_when_idle = self
                            .running
                            .iter()
                            .find(|s| s.req.id == seq_id)
                            .is_some_and(|s| {
                                s.all_tokens.len().div_ceil(bs) <= self.kv_pool.total_blocks()
                            });
                        if self.running.len() > 1 && fits_when_idle {
                            warn!(
                                seq_id,
                                base_pos,
                                extra_tokens = extra,
                                free_blocks = self.kv_pool.free_blocks(),
                                "PP speculative commit KV pressure; preempting sequence cleanly"
                            );
                            if let Some(pos) = self.running.iter().position(|s| s.req.id == seq_id)
                            {
                                self.preempt_running_at(pos);
                            }
                        } else {
                            warn!(
                                seq_id,
                                base_pos,
                                extra_tokens = extra,
                                free_blocks = self.kv_pool.free_blocks(),
                                "PP speculative commit exhausted KV blocks; finishing sequence"
                            );
                            let (prompt_tokens, cached_tokens, text_delta) = self
                                .detok_states
                                .remove(&seq_id)
                                .map_or((0, 0, String::new()), |d| {
                                    let tail = d.decoded_text[d.emitted_len..].to_string();
                                    (d.prompt_len, d.cached_tokens, tail)
                                });
                            if let Some(seq) = self.running.iter().find(|s| s.req.id == seq_id) {
                                let _ = seq.req.tx.send(TokenOutput {
                                    token_id: -1,
                                    text_delta,
                                    finish_reason: Some(FinishReason::Length),
                                    prompt_tokens: if prompt_tokens > 0 {
                                        prompt_tokens
                                    } else {
                                        seq.req.prompt_tokens.len()
                                    },
                                    cached_tokens,
                                    completion_tokens: seq.generated_tokens.len(),
                                    logprob_info: None,
                                    matched_stop: None,
                                });
                            }
                            finished_ids.push(seq_id);
                            stats.finished_seqs += 1;
                        }
                        continue;
                    }
                }
                if let Some(seq) = self.running.iter().find(|s| s.req.id == seq_id) {
                    super::vision_prefix::commit_decode_kv_prefix(
                        &mut self.kv_pool,
                        self.hybrid_cache.is_some(),
                        seq,
                    );
                }
            }
        }

        self.free_finished_seqs(&finished_ids);
        stats
    }

    // =========================================================================
    // Fast & Synchronous MTP/DFlash2 Speculative Round Commit Paths
    // =========================================================================

    /// Fast integer-only MTP speculative round commit (zero detokenization on the hot path).
    pub fn commit_mtp_round_fast(
        &mut self,
        scheduled: &ScheduledMtpRound,
        drafts: &[i32],
        verify: &[i32],
        bucket_size: Option<usize>,
    ) -> (StepCommitStats, Option<MtpSyncInput>, Vec<DeferredToken>) {
        self.commit_mtp_round_fast_with_counts(scheduled, drafts, verify, None, None, bucket_size)
    }

    /// Fast integer-only MTP/DFlash2 commit supporting both greedy draft matching and GPU
    /// stochastic rejection sampling.
    pub fn commit_mtp_round_fast_with_counts(
        &mut self,
        scheduled: &ScheduledMtpRound,
        drafts: &[i32],
        verify: &[i32],
        accepted_counts: Option<&[i32]>,
        logprobs: Option<&[Option<TokenLogprobInfo>]>,
        bucket_size: Option<usize>,
    ) -> (StepCommitStats, Option<MtpSyncInput>, Vec<DeferredToken>) {
        let mut stats = StepCommitStats::default();
        let k = scheduled.round.mtp_steps as usize;
        let k1 = k + 1;
        let b = scheduled.seq_ids.len();
        // Suffix-drafted rounds feed the suffix drafter, not the model drafter's acceptance
        // statistics; the worker's returned drafts say which tokens were actually verified.
        let suffix_used =
            scheduled.suffix_round && drafts == scheduled.round.external_drafts.as_slice();

        let mut sync_tokens = vec![0i32; b * k1];
        let mut accept_indices = vec![0i32; b];
        let mut mtp_seq_slots = vec![-1i32; b];
        let mut any_alive = false;
        let mut finished_ids = Vec::new();
        let mut deferred = Vec::with_capacity(b * k1);
        let max_ctx = self.max_context;
        let now = Instant::now();

        if !scheduled.hicache_prefetch_ops.is_empty() {
            self.kv_pool
                .unpin_hicache_prefetch_ops(&scheduled.hicache_prefetch_ops);
        }

        for i in 0..b {
            let cand_slice = &scheduled.round.out_state_slots[i * k1..(i + 1) * k1];
            let Some(seq) = self
                .running
                .iter_mut()
                .find(|s| s.req.id == scheduled.seq_ids[i])
            else {
                for &slot in cand_slice {
                    self.free_gdn_slots.push_back(slot);
                    stats.freed_gdn_slots = true;
                }
                continue;
            };

            if let Some(prev) = seq.last_token_at {
                self.policy
                    .observe_itl_ms(now.saturating_duration_since(prev).as_secs_f64() * 1000.0);
            }
            seq.last_token_at = Some(now);

            let seq_verify = &verify[i * k1..(i + 1) * k1];
            let j = if let Some(counts) = accepted_counts {
                (counts[i] - 1).clamp(0, k as i32) as usize
            } else {
                let seq_drafts = &drafts[i * k..(i + 1) * k];
                let mut m = 0usize;
                while m < k && seq_drafts[m] == seq_verify[m] {
                    m += 1;
                }
                m
            };

            let chosen_gdn_slot = cand_slice[j];
            self.free_gdn_slots.push_back(scheduled.old_gdn_slots[i]);
            stats.freed_gdn_slots = true;
            for (t, &slot) in cand_slice.iter().enumerate() {
                if t != j {
                    self.free_gdn_slots.push_back(slot);
                    stats.freed_gdn_slots = true;
                }
            }
            seq.gdn_slot = chosen_gdn_slot;

            let old_kv_len = seq.kv_len;
            if suffix_used {
                self.suffix.observe(seq.req.id, j, k);
                stats.suffix_rounds += 1;
                stats.suffix_draft_proposed += k;
                stats.suffix_draft_accepted += j;
            } else {
                self.adaptive_spec.observe_round(seq.req.id, j, k);
            }
            stats.mtp_rounds += 1;
            stats.mtp_draft_proposed += k;
            stats.mtp_draft_accepted += j;
            stats.mtp_verified_tokens += j + 1;

            for t in 0..=j {
                sync_tokens[i * k1 + t] = seq_verify[t];
            }
            accept_indices[i] = j as i32;

            let mut finished = false;
            let mut emitted = 0usize;
            for (t, &tok) in seq_verify[..=j].iter().enumerate() {
                stats.decode_tokens += 1;
                emitted += 1;
                let lp = logprobs.and_then(|arr| arr.get(i * k1 + t).cloned().flatten());
                let item = Self::stage_token_for_seq(seq, tok, lp, &self.eos_token_ids, max_ctx);
                let done = item.finish_reason.is_some();
                deferred.push(item);
                if done {
                    finished = true;
                    break;
                }
            }
            stats.mtp_accepted_tokens += emitted;
            stats.mtp_draft_delivered += emitted.min(j);

            seq.kv_len = old_kv_len + emitted;
            if emitted < k1 && self.kv_pool.rollback_seq_len(seq.req.id, seq.kv_len) > 0 {
                stats.rolled_back_kv_blocks = true;
            }
            super::vision_prefix::commit_decode_kv_prefix(
                &mut self.kv_pool,
                self.hybrid_cache.is_some(),
                seq,
            );

            if finished {
                finished_ids.push(seq.req.id);
                stats.finished_seqs += 1;
            } else {
                seq.mtp_ready = true;
                mtp_seq_slots[i] = seq.mtp_slot;
                any_alive = true;
            }
        }

        self.free_finished_seqs(&finished_ids);
        if tracing::enabled!(target: "onecat_engine::step_batch", tracing::Level::DEBUG) {
            tracing::debug!(
                target: "onecat_engine::step_batch",
                phase = "mtp_commit",
                batch_width = b,
                k,
                seq_ids = ?scheduled.seq_ids,
                accept_indices = ?accept_indices,
                trimmed = stats.mtp_verified_tokens.saturating_sub(stats.mtp_accepted_tokens),
                finished = ?finished_ids,
                materialize_logits = scheduled.round.materialize_logits,
                "committed mtp round"
            );
        }

        let sync_input = if any_alive {
            Some(MtpSyncInput {
                num_seqs: b as i32,
                mtp_steps: k as i32,
                sync_tokens,
                accept_indices,
                mtp_seq_slots,
                bucket_size,
            })
        } else {
            None
        };
        (stats, sync_input, deferred)
    }

    /// Synchronous MTP round commit.
    pub fn commit_mtp_round<T: TokenizerDecode + ?Sized>(
        &mut self,
        scheduled: &ScheduledMtpRound,
        drafts: &[i32],
        verify: &[i32],
        bucket_size: Option<usize>,
        tokenizer: &T,
    ) -> (StepCommitStats, Option<MtpSyncInput>) {
        self.commit_mtp_round_with_counts(
            scheduled,
            drafts,
            verify,
            None,
            None,
            bucket_size,
            tokenizer,
        )
    }

    /// Synchronous MTP/DFlash2 commit supporting GPU stochastic rejection counts + logprobs.
    #[allow(clippy::too_many_arguments)]
    pub fn commit_mtp_round_with_counts<T: TokenizerDecode + ?Sized>(
        &mut self,
        scheduled: &ScheduledMtpRound,
        drafts: &[i32],
        verify: &[i32],
        accepted_counts: Option<&[i32]>,
        logprobs: Option<&[Option<TokenLogprobInfo>]>,
        bucket_size: Option<usize>,
        tokenizer: &T,
    ) -> (StepCommitStats, Option<MtpSyncInput>) {
        if !scheduled.has_stop_strings {
            let (stats, sync_input, deferred) = self.commit_mtp_round_fast_with_counts(
                scheduled,
                drafts,
                verify,
                accepted_counts,
                logprobs,
                bucket_size,
            );
            self.flush_emissions(deferred, tokenizer);
            return (stats, sync_input);
        }

        let mut stats = StepCommitStats::default();
        let k = scheduled.round.mtp_steps as usize;
        let k1 = k + 1;
        let b = scheduled.seq_ids.len();
        // Suffix-drafted rounds feed the suffix drafter, not the model drafter's acceptance
        // statistics; the worker's returned drafts say which tokens were actually verified.
        let suffix_used =
            scheduled.suffix_round && drafts == scheduled.round.external_drafts.as_slice();

        let mut sync_tokens = vec![0i32; b * k1];
        let mut accept_indices = vec![0i32; b];
        let mut mtp_seq_slots = vec![-1i32; b];
        let mut any_alive = false;
        let mut finished_ids = Vec::new();
        let max_ctx = self.max_context;
        let now = Instant::now();

        if !scheduled.hicache_prefetch_ops.is_empty() {
            self.kv_pool
                .unpin_hicache_prefetch_ops(&scheduled.hicache_prefetch_ops);
        }

        for i in 0..b {
            let cand_slice = &scheduled.round.out_state_slots[i * k1..(i + 1) * k1];
            let Some(seq) = self
                .running
                .iter_mut()
                .find(|s| s.req.id == scheduled.seq_ids[i])
            else {
                for &slot in cand_slice {
                    self.free_gdn_slots.push_back(slot);
                    stats.freed_gdn_slots = true;
                }
                continue;
            };

            if let Some(prev) = seq.last_token_at {
                self.policy
                    .observe_itl_ms(now.saturating_duration_since(prev).as_secs_f64() * 1000.0);
            }
            seq.last_token_at = Some(now);

            let seq_verify = &verify[i * k1..(i + 1) * k1];
            let j = if let Some(counts) = accepted_counts {
                (counts[i] - 1).clamp(0, k as i32) as usize
            } else {
                let seq_drafts = &drafts[i * k..(i + 1) * k];
                let mut m = 0usize;
                while m < k && seq_drafts[m] == seq_verify[m] {
                    m += 1;
                }
                m
            };

            let chosen_gdn_slot = cand_slice[j];
            self.free_gdn_slots.push_back(scheduled.old_gdn_slots[i]);
            stats.freed_gdn_slots = true;
            for (t, &slot) in cand_slice.iter().enumerate() {
                if t != j {
                    self.free_gdn_slots.push_back(slot);
                    stats.freed_gdn_slots = true;
                }
            }
            seq.gdn_slot = chosen_gdn_slot;

            let old_kv_len = seq.kv_len;
            if suffix_used {
                self.suffix.observe(seq.req.id, j, k);
                stats.suffix_rounds += 1;
                stats.suffix_draft_proposed += k;
                stats.suffix_draft_accepted += j;
            } else {
                self.adaptive_spec.observe_round(seq.req.id, j, k);
            }
            stats.mtp_rounds += 1;
            stats.mtp_draft_proposed += k;
            stats.mtp_draft_accepted += j;
            stats.mtp_verified_tokens += j + 1;

            for t in 0..=j {
                sync_tokens[i * k1 + t] = seq_verify[t];
            }
            accept_indices[i] = j as i32;

            let mut finished = false;
            let mut emitted = 0usize;
            if let Some(detok) = self.detok_states.get_mut(&seq.req.id) {
                for (t, &tok) in seq_verify[..=j].iter().enumerate() {
                    stats.decode_tokens += 1;
                    emitted += 1;
                    let lp = logprobs.and_then(|arr| arr.get(i * k1 + t).cloned().flatten());
                    let item =
                        Self::stage_token_for_seq(seq, tok, lp, &self.eos_token_ids, max_ctx);
                    if emit_deferred_token(detok, &item, tokenizer) {
                        finished = true;
                        break;
                    }
                }
            }
            stats.mtp_accepted_tokens += emitted;
            stats.mtp_draft_delivered += emitted.min(j);

            seq.kv_len = old_kv_len + emitted;
            if emitted < k1 && self.kv_pool.rollback_seq_len(seq.req.id, seq.kv_len) > 0 {
                stats.rolled_back_kv_blocks = true;
            }
            super::vision_prefix::commit_decode_kv_prefix(
                &mut self.kv_pool,
                self.hybrid_cache.is_some(),
                seq,
            );

            if finished {
                self.detok_states.remove(&seq.req.id);
                finished_ids.push(seq.req.id);
                stats.finished_seqs += 1;
            } else {
                seq.mtp_ready = true;
                mtp_seq_slots[i] = seq.mtp_slot;
                any_alive = true;
            }
        }

        self.free_finished_seqs(&finished_ids);
        if tracing::enabled!(target: "onecat_engine::step_batch", tracing::Level::DEBUG) {
            tracing::debug!(
                target: "onecat_engine::step_batch",
                phase = "mtp_commit",
                batch_width = b,
                k,
                seq_ids = ?scheduled.seq_ids,
                accept_indices = ?accept_indices,
                trimmed = stats.mtp_verified_tokens.saturating_sub(stats.mtp_accepted_tokens),
                finished = ?finished_ids,
                materialize_logits = scheduled.round.materialize_logits,
                "committed mtp round"
            );
        }

        let sync_input = if any_alive {
            Some(MtpSyncInput {
                num_seqs: b as i32,
                mtp_steps: k as i32,
                sync_tokens,
                accept_indices,
                mtp_seq_slots,
                bucket_size,
            })
        } else {
            None
        };
        (stats, sync_input)
    }
}

#[cfg(test)]
#[path = "commit_mtp_tests.rs"]
mod mtp_commit_tests;
