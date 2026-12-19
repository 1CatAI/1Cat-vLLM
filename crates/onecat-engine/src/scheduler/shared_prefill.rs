// SPDX-License-Identifier: Apache-2.0
//! Shared-prefix co-prefill for hybrid (recurrent-state) models.
//!
//! A recurrent state can only be resumed where it was saved, so requests that share a long prefix
//! but end differently (parallel agents on one context) reuse it only if a checkpoint exists at
//! the fork. When a waiting request shares a prefix with a prompt that is being prefilled, the
//! prompt in flight gets a checkpoint at the fork and the waiting request holds until it is there.

use super::lane::MIN_LANE_CHUNK_TOKENS;
use super::vision_prefix::common_multimodal_prefix_len;
use super::{ContinuousScheduler, WaitingRequest};

/// Shared tokens a request must save by waiting; below this, prefilling them again is cheaper.
pub(super) const MIN_SHARED_PREFILL_TOKENS: usize = 2_048;

/// `waiting` request held until prompt `peer_id` has prefilled (and saved) `[0..until)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SharedPrefillHold {
    peer_id: u64,
    until: usize,
}

/// Adds `at` to a prompt's checkpoint targets with endpoint (not periodic) priority.
fn add_fork_target(targets: &mut Vec<usize>, periodic: &mut Vec<usize>, at: usize) {
    if let Ok(i) = periodic.binary_search(&at) {
        periodic.remove(i);
    }
    if let Err(i) = targets.binary_search(&at) {
        targets.insert(i, at);
    }
}

impl ContinuousScheduler {
    /// `true` while the prompt that `w` waits for is in flight and has not reached the fork. Read
    /// from the live prompt each time, so a cancelled, requeued or overtaken one never blocks.
    pub(super) fn is_waiting_on_shared_prefill(&self, w: &WaitingRequest) -> bool {
        let Some(hold) = w.shared_hold else {
            return false;
        };
        self.running
            .iter()
            .any(|s| s.req.id == hold.peer_id && s.prompt_processed < hold.until)
            || self
                .lane
                .jobs
                .iter()
                .any(|j| j.req.id == hold.peer_id && j.computed_tokens < hold.until)
    }

    /// Re-evaluates every waiting request that is not already held.
    pub(super) fn refresh_shared_prefill_holds(&mut self) {
        if self.hybrid_cache.is_none()
            || !self.allow_prefix_reuse
            || (self.lane.jobs.is_empty() && !self.running.iter().any(|s| s.is_prefilling()))
        {
            return;
        }
        for idx in 0..self.waiting.len() {
            if self.is_waiting_on_shared_prefill(&self.waiting[idx]) {
                continue;
            }
            let hold = self.find_shared_prefill(&self.waiting[idx]);
            if let Some(h) = hold {
                self.plan_fork_checkpoint(h);
            }
            self.waiting[idx].shared_hold = hold;
        }
    }

    /// Finds the in-flight prompt that will reach the longest prefix shared with `w`, if waiting
    /// for it saves at least [`MIN_SHARED_PREFILL_TOKENS`] and it is not behind what `w` has cached.
    fn find_shared_prefill(&self, w: &WaitingRequest) -> Option<SharedPrefillHold> {
        let bs = self.kv_pool.block_size();
        let (prompt, tenant) = (&w.req.prompt_tokens, w.req.lora_hash());
        if bs == 0
            || prompt.len() <= MIN_SHARED_PREFILL_TOKENS
            || !w.req.vision_images.is_empty()
            || w.req.prefix_leader_id.is_some()
        {
            return None;
        }
        let in_flight = self
            .running
            .iter()
            .filter(|s| s.is_prefilling())
            .map(|s| (&s.req, s.prompt_processed, 1))
            .chain(
                self.lane
                    .jobs
                    .iter()
                    .map(|j| (&j.req, j.computed_tokens, MIN_LANE_CHUNK_TOKENS)),
            );
        let mut best: Option<(SharedPrefillHold, usize)> = None;
        for (peer, done, min_ahead) in in_flight {
            if peer.lora_hash() != tenant || !peer.vision_images.is_empty() {
                continue;
            }
            let common = common_multimodal_prefix_len(&peer.prompt_tokens, &[], prompt, &[]);
            let last = peer.prompt_tokens.len().min(prompt.len()).saturating_sub(1);
            let until = (common.min(last) / bs) * bs;
            if until >= MIN_SHARED_PREFILL_TOKENS
                && until >= done.saturating_add(min_ahead)
                && best.is_none_or(|(b, _)| until > b.until)
            {
                let hold = SharedPrefillHold {
                    peer_id: peer.id,
                    until,
                };
                best = Some((hold, done));
            }
        }
        let (hold, done) = best?;
        let resident = self.peek_resident_hashes(prompt, &[], tenant);
        let cached = self.peek_matched_prefix_blocks(&resident) * bs;
        (done >= cached && hold.until - cached >= MIN_SHARED_PREFILL_TOKENS).then_some(hold)
    }

    /// Makes the in-flight prompt stop at the fork and save its recurrent state there.
    fn plan_fork_checkpoint(&mut self, hold: SharedPrefillHold) {
        if let Some(s) = self.running.iter_mut().find(|s| s.req.id == hold.peer_id) {
            add_fork_target(
                &mut s.checkpoint_targets,
                &mut s.periodic_checkpoints,
                hold.until,
            );
        } else if let Some(j) = self.lane.jobs.iter_mut().find(|j| j.req.id == hold.peer_id) {
            add_fork_target(
                &mut j.checkpoint_targets,
                &mut j.periodic_checkpoints,
                hold.until,
            );
            if j.target_lane_tokens.saturating_sub(hold.until) < MIN_LANE_CHUNK_TOKENS {
                j.target_lane_tokens = j.target_lane_tokens.min(hold.until);
            }
        }
    }
}
