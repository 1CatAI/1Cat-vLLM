// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Shared Speculative Driver Trait, Round Helpers & Model-Free N-gram Lookup Drafter.

use anyhow::Result;
use onecat_ops::{Comm, GraphCache, OnecatStream, Session};

use crate::{MtpRoundInput, MtpSyncInput, StepInput};

/// Unified result of one speculative Draft -> Verify round.
#[derive(Debug, Clone)]
pub struct SpecRoundOutcome {
    pub draft_tokens: Vec<i32>,
    pub verify_tokens: Vec<i32>,
}

/// Shared trait capturing the common Draft -> Verify -> Sync lifecycle across MTP, DFlash2,
/// DSpark/Markov, and model-free N-gram lookup drafters.
pub trait SpeculativeDriver {
    fn is_active(&self) -> bool;
    fn draft_steps(&self) -> usize;
    fn max_batch(&self) -> usize;

    fn on_prefill_sync(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        input: &StepInput,
        sampled_tokens: &[i32],
        stream: OnecatStream,
    ) -> Result<()>;

    fn run_spec_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<SpecRoundOutcome>;

    fn on_post_verify_sync(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()>;
}

/// Shared host bookkeeping helpers for speculative verification & rejection alignment.
pub struct SpecRoundHelpers;

impl SpecRoundHelpers {
    /// Computes exact greedy acceptance count `j in 0..=k` for one sequence given `drafts[..k]`
    /// and `verify[..k+1]` (returns index `j` of the final accepted token in `verify`).
    #[inline]
    pub fn greedy_accept_index(drafts: &[i32], verify: &[i32]) -> usize {
        let k = drafts.len().min(verify.len().saturating_sub(1));
        let mut accepted = 0usize;
        while accepted < k && verify[accepted] == drafts[accepted] {
            accepted += 1;
        }
        accepted
    }

    /// Clamps `accept_indices[b]` into `0..=k` safely without panicking on short slices.
    #[inline]
    pub fn clamped_accept_index(accept_indices: &[i32], seq_idx: usize, k: usize) -> usize {
        accept_indices
            .get(seq_idx)
            .copied()
            .unwrap_or(0)
            .clamp(0, k as i32) as usize
    }

    /// Builds `[actual_b * (k + 1)]` verify input tokens `[last_accepted_b, draft_{b,0}..draft_{b,k-1}]`.
    pub fn build_verify_tokens(
        last_accepted: &[i32],
        drafts: &[i32],
        actual_b: usize,
        k: usize,
        out: &mut [i32],
    ) {
        let k1 = k + 1;
        for b in 0..actual_b {
            out[b * k1] = last_accepted[b];
            for j in 0..k {
                out[b * k1 + 1 + j] = drafts[b * k + j];
            }
        }
    }
}

/// Model-free, zero-VRAM N-gram / Prompt-Lookup speculative drafter.
///
/// Tracks per-sequence token histories indexed by `mtp_seq_slot` and matches the longest
/// suffix n-gram (`max_ngram` down to `min_ngram`) against the prior history to propose
/// up to `steps` continuation tokens deterministically on CPU (~1 us/round, identical on all TP ranks).
pub struct NgramLookupDrafter {
    steps: usize,
    max_batch: usize,
    min_ngram: usize,
    max_ngram: usize,
    max_history_tokens: usize,
    histories: Vec<Vec<i32>>,
}

impl NgramLookupDrafter {
    pub fn new(steps: usize, max_batch: usize, max_slots: usize) -> Self {
        let steps = steps.clamp(1, 7);
        let max_batch = max_batch.max(1);
        let num_slots = max_slots.max(max_batch + 2);
        Self {
            steps,
            max_batch,
            min_ngram: 2,
            max_ngram: 5,
            max_history_tokens: 16_384,
            histories: (0..num_slots).map(|_| Vec::new()).collect(),
        }
    }

    #[inline]
    pub fn steps(&self) -> usize {
        self.steps
    }

    #[inline]
    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn reset_slot(&mut self, slot: i32) {
        if slot >= 0 && (slot as usize) < self.histories.len() {
            self.histories[slot as usize].clear();
        }
    }

    fn push_tokens(&mut self, slot: i32, tokens: &[i32]) {
        if slot < 0 || tokens.is_empty() {
            return;
        }
        let idx = slot as usize;
        if idx >= self.histories.len() {
            self.histories.resize_with(idx + 1, Vec::new);
        }
        let hist = &mut self.histories[idx];
        hist.extend_from_slice(tokens);
        if hist.len() > self.max_history_tokens {
            let excess = hist.len() - self.max_history_tokens;
            hist.drain(..excess);
        }
    }

    /// Records prefill prompt chunks and newly sampled first token for sequences in `input`.
    pub fn observe_prefill(&mut self, input: &StepInput, sampled_tokens: &[i32]) {
        let num_seqs = input.num_seqs.max(0) as usize;
        for s in 0..num_seqs {
            let slot = input.mtp_seq_slots.get(s).copied().unwrap_or(-1);
            if slot < 0 {
                continue;
            }
            let start = input.query_start_loc.get(s).copied().unwrap_or(0).max(0) as usize;
            let end = input
                .query_start_loc
                .get(s + 1)
                .copied()
                .unwrap_or(start as i32)
                .max(start as i32) as usize;
            // Reset slot on fresh sequence start (position 0 at start of chunk).
            if start < input.positions.len() && input.positions[start] == 0 {
                self.reset_slot(slot);
            }
            if end <= input.token_ids.len() && end > start {
                self.push_tokens(slot, &input.token_ids[start..end]);
            }
            if input.mtp_produces_output.get(s).copied().unwrap_or(false)
                && let Some(&tok) = sampled_tokens.get(s)
            {
                self.push_tokens(slot, &[tok]);
            }
        }
    }

    /// Records accepted tokens after a verify round (and clears finished sequences with slot < 0).
    pub fn observe_sync(&mut self, sync: &MtpSyncInput) {
        let num_seqs = sync.num_seqs.max(0) as usize;
        let k1 = (sync.mtp_steps.max(0) as usize) + 1;
        for s in 0..num_seqs {
            let slot = sync.mtp_seq_slots.get(s).copied().unwrap_or(-1);
            if slot < 0 {
                continue;
            }
            let acc_idx = SpecRoundHelpers::clamped_accept_index(
                &sync.accept_indices,
                s,
                sync.mtp_steps.max(0) as usize,
            );
            let row_start = s * k1;
            let row_end = (row_start + acc_idx + 1).min(sync.sync_tokens.len());
            if row_end > row_start {
                self.push_tokens(slot, &sync.sync_tokens[row_start..row_end]);
            }
        }
    }

    /// Drafts `k` speculative tokens for one sequence slot, preferring the most recent match
    /// of the longest suffix n-gram (`max_ngram..=min_ngram`). Falls back deterministically
    /// to repeating `last_token` when no n-gram matches yet.
    pub fn draft_for_slot(&self, slot: i32, last_token: i32, k: usize, out: &mut [i32]) {
        if k == 0 || out.len() < k {
            return;
        }
        if slot >= 0 && (slot as usize) < self.histories.len() {
            let hist = &self.histories[slot as usize];
            let n = hist.len();
            if n > self.min_ngram {
                let max_n = self.max_ngram.min(n - 1);
                for ngram in (self.min_ngram..=max_n).rev() {
                    let needle = &hist[n - ngram..n];
                    // Search backwards for most recent prior occurrence with >= 1 continuation token.
                    let last_start = n - ngram - 1;
                    for start in (0..=last_start).rev() {
                        if &hist[start..start + ngram] == needle {
                            let cont_start = start + ngram;
                            let avail = n - cont_start;
                            let take = avail.min(k);
                            out[..take].copy_from_slice(&hist[cont_start..cont_start + take]);
                            if take < k {
                                let fill = out[take - 1];
                                out[take..k].fill(fill);
                            }
                            return;
                        }
                    }
                }
            }
        }
        out[..k].fill(last_token);
    }

    /// Drafts `[actual_b * k]` speculative tokens for a batch described by `MtpRoundInput`.
    pub fn draft_batch(&self, round: &MtpRoundInput) -> Vec<i32> {
        let actual_b = round.num_seqs.max(0) as usize;
        let k = round.mtp_steps.max(0) as usize;
        let mut drafts = vec![0i32; actual_b * k];
        for b in 0..actual_b {
            let slot = round.mtp_seq_slots.get(b).copied().unwrap_or(-1);
            let last_tok = round.last_accepted_tokens.get(b).copied().unwrap_or(0);
            self.draft_for_slot(slot, last_tok, k, &mut drafts[b * k..(b + 1) * k]);
        }
        drafts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_lookup_matches_longest_recent_suffix_and_falls_back_cleanly() {
        let mut drafter = NgramLookupDrafter::new(4, 8, 16);
        let prompt = vec![10, 20, 30, 40, 50, 60, 70, 20, 30, 40];
        let step = StepInput {
            token_ids: prompt,
            positions: (0..10).collect(),
            slot_mapping: (0..10).collect(),
            block_table: vec![0],
            max_blocks_per_seq: 1,
            seq_lens: vec![10],
            query_start_loc: vec![0, 10],
            state_slots: vec![0],
            reset_state_slots: vec![],
            logit_token_indices: vec![9],
            num_seqs: 1,
            num_tokens: 10,
            max_q_len: 10,
            max_kv_len: 10,
            is_pure_decode: false,
            mtp_shifted_tokens: vec![],
            mtp_seq_slots: vec![3],
            mtp_produces_output: vec![false],
            engram_prefix_seeds: vec![],
            vision_inputs: vec![],
            mrope_positions: None,
            rope_pos_deltas: vec![],
            lora_adapter_ids: vec![],
        };
        drafter.observe_prefill(&step, &[]);

        let mut out = [0i32; 4];
        drafter.draft_for_slot(3, 40, 4, &mut out);
        // Suffix [20, 30, 40] matches at index 1..4 -> continuation [50, 60, 70, 20]
        assert_eq!(out, [50, 60, 70, 20]);

        // Unseen slot falls back deterministically to repeating last_token
        drafter.draft_for_slot(9, 99, 4, &mut out);
        assert_eq!(out, [99, 99, 99, 99]);

        // Sync appends accepted tokens and updates suffix match
        let sync = MtpSyncInput {
            num_seqs: 1,
            mtp_steps: 4,
            sync_tokens: vec![50, 60, 70, 0, 0],
            accept_indices: vec![2],
            mtp_seq_slots: vec![3],
            bucket_size: None,
        };
        drafter.observe_sync(&sync);
        drafter.draft_for_slot(3, 70, 3, &mut out[..3]);
        assert_eq!(&out[..3], &[20, 30, 40]);

        assert_eq!(
            SpecRoundHelpers::greedy_accept_index(&[50, 60, 70, 20], &[50, 60, 99, 0, 0]),
            2
        );
        assert_eq!(
            SpecRoundHelpers::greedy_accept_index(&[50, 60], &[50, 60, 70]),
            2
        );
    }
}
