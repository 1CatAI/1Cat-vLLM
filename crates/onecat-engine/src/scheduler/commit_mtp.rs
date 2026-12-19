// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Fast & Synchronous MTP/DFlash2 Speculative Round Commit Paths.

use onecat_models::MtpSyncInput;
use tokenizers::Tokenizer;

use crate::request::TokenLogprobInfo;

use super::detokenizer::{DeferredToken, emit_deferred_token};
use super::{ContinuousScheduler, ScheduledMtpRound, StepCommitStats};

impl ContinuousScheduler {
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

    /// Fast integer-only MTP/DFlash2 commit supporting both greedy draft matching
    /// (`accepted_counts == None`) and GPU stochastic rejection sampling
    /// (`accepted_counts == Some(counts)` + optional logprobs).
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
                }
                continue;
            };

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
            for (t, &slot) in cand_slice.iter().enumerate() {
                if t != j {
                    self.free_gdn_slots.push_back(slot);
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
            if emitted < k1 {
                self.kv_pool.rollback_seq_len(seq.req.id, seq.kv_len);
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

    /// Synchronous MTP round commit (used when `stop_strings` is active or by callers that do
    /// not overlap detokenization).
    pub fn commit_mtp_round(
        &mut self,
        scheduled: &ScheduledMtpRound,
        drafts: &[i32],
        verify: &[i32],
        bucket_size: Option<usize>,
        tokenizer: &Tokenizer,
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
    pub fn commit_mtp_round_with_counts(
        &mut self,
        scheduled: &ScheduledMtpRound,
        drafts: &[i32],
        verify: &[i32],
        accepted_counts: Option<&[i32]>,
        logprobs: Option<&[Option<TokenLogprobInfo>]>,
        bucket_size: Option<usize>,
        tokenizer: &Tokenizer,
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
                }
                continue;
            };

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
            for (t, &slot) in cand_slice.iter().enumerate() {
                if t != j {
                    self.free_gdn_slots.push_back(slot);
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
            if emitted < k1 {
                self.kv_pool.rollback_seq_len(seq.req.id, seq.kv_len);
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
mod tests;
