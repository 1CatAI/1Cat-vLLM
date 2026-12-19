// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.x — Suffix-drafted speculative rounds (opt-in; see `suffix_draft`).

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use onecat_plan::SPEC_VERIFY_K_CEIL;

use super::{ContinuousScheduler, ScheduledMtpRound};

impl ContinuousScheduler {
    /// The suffix-draft switch and support flag, so a rebuilt scheduler (wake) keeps them.
    pub fn suffix_switch(&self) -> (Arc<AtomicBool>, bool) {
        self.suffix.switch()
    }

    /// Schedules a round that verifies suffix drafts instead of running the model drafter, when
    /// every draftable row has a strong full-width match at the widest captured K.
    ///
    /// Mixed or missing matches leave the round to the model drafter unchanged (a partial
    /// override would still pay the draft forward). Sampled, logprob or grammar-constrained rows
    /// also stay on the model drafter: their verify path consumes the model's logits.
    pub(super) fn try_suffix_round(&mut self, rows: &[usize]) -> Option<ScheduledMtpRound> {
        if !self.suffix.active() || rows.is_empty() || rows.len() > self.mtp_max_batch {
            return None;
        }
        let live: HashSet<u64> = self.running.iter().map(|s| s.req.id).collect();
        self.suffix.retain_live(&live);
        if rows.iter().any(|&i| {
            let req = &self.running[i].req;
            req.token_mask.is_some() || !req.sampling.is_pure_greedy()
        }) {
            return None;
        }
        // Stage 2 (wide verification): suffix spans may verify wider than the model drafter's
        // step count, up to the fused-GDN ceiling; captured tiers include the wide tier when
        // its verify+sync graphs captured successfully. Candidate widths are the captured ones
        // that fit the GDN slot window and KV budget, widest first (the wide tier only fits
        // small batches; larger ones fall back to the drafter's widths).
        let mut widths: Vec<usize> = self
            .adaptive_spec
            .allowed_ks_for_rows(rows.len())?
            .into_iter()
            .filter(|&k| (1..=SPEC_VERIFY_K_CEIL).contains(&k))
            .collect();
        widths.sort_unstable_by(|a, b| b.cmp(a));
        widths.dedup();
        // Wider than the drafter only while every row's copy runs verbatim (see `wide_ok`).
        if !rows
            .iter()
            .all(|&i| self.suffix.wide_ok(self.running[i].req.id))
        {
            let depth = self.mtp_steps;
            widths.retain(|&k| k <= depth);
        }
        widths.retain(|&k| self.width_fits(rows, k));
        if widths.is_empty() {
            return None;
        }
        // Every row is synced and drafted (no early exit) so each row's index and cooldown
        // advance once per round regardless of its neighbours. Each row drafts its widest
        // available width; the round verifies the narrowest of those (a captured width).
        let mut per_row: Vec<Vec<i32>> = Vec::with_capacity(rows.len());
        let mut all_hit = true;
        for &i in rows {
            let seq = &self.running[i];
            match self.suffix.draft_widest(
                seq.req.id,
                &seq.req.prompt_tokens,
                &seq.generated_tokens,
                &widths,
            ) {
                Some(d) => per_row.push(d),
                None => all_hit = false,
            }
        }
        if !all_hit {
            return None;
        }
        let k = per_row.iter().map(Vec::len).min()?;
        let mut drafts = Vec::with_capacity(rows.len() * k);
        for d in &per_row {
            drafts.extend_from_slice(&d[..k]);
        }
        let mut round = self.build_mtp_round(rows, k)?;
        if !round.round.materialize_logits {
            round.round.external_drafts = drafts;
            round.suffix_round = true;
        }
        Some(round)
    }
}

#[cfg(test)]
#[path = "suffix_round_tests.rs"]
mod tests;
