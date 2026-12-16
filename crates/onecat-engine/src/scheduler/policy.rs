// SPDX-License-Identifier: Apache-2.0
//! Choose members before reserving state. Every dispatched GPU step remains pure.

use super::{ActiveSequence, ContinuousScheduler, GenerateRequest, ScheduledWork};

#[derive(Default)]
pub(super) struct StepPolicy {
    seconds_per_token: Option<f64>,
    cost_from_full_step: bool,
    decode_due: bool,
    ordinary_due: bool,
    pp_stages: usize,
    pp_prefill_streak: usize,
    pp_decode_burst: usize,
    pp_tail_hold_steps: usize,
    pub(super) prefill_yields: u64,
}

impl StepPolicy {
    pub(super) fn set_pp_stages(&mut self, stages: usize) {
        self.pp_stages = stages;
    }

    pub(super) fn pp_stages(&self) -> usize {
        self.pp_stages
    }

    pub(super) fn reset_turns(&mut self) {
        self.decode_due = false;
        self.ordinary_due = false;
        self.pp_prefill_streak = 0;
        self.pp_decode_burst = 0;
        self.pp_tail_hold_steps = 0;
    }

    pub(super) fn note_pp_tail_hold(&mut self) {
        self.pp_tail_hold_steps = self.pp_tail_hold_steps.saturating_add(1);
    }

    pub(super) fn clear_pp_tail_hold(&mut self) {
        self.pp_tail_hold_steps = 0;
    }

    pub(super) fn clear_prefill_turn(&mut self) {
        self.decode_due = false;
        self.pp_decode_burst = 0;
    }

    pub(super) fn decode_due(&mut self) -> bool {
        if self.pp_stages > 1 {
            if self.pp_decode_burst > 0 {
                self.pp_decode_burst -= 1;
                self.decode_due = self.pp_decode_burst > 0;
                return true;
            }
            self.decode_due = false;
            return false;
        }
        std::mem::take(&mut self.decode_due)
    }

    pub(super) fn after_prefill(&mut self, mixed: bool, produces_output: bool) {
        if self.pp_stages <= 1 {
            self.decode_due = mixed;
            return;
        }
        // In multi-node PP, every prefill -> decode switch drains all pipeline stages (~3 chunks).
        // Stream full `pp_stages` chunks (1 complete pipeline wave) between drains when mixed, and
        // piggyback a `pp_stages`-round decode burst right after any output-producing chunk (which
        // already drained the pipeline to emit Token 1) so short-output or active decoders advance
        // cleanly without fragmenting remaining prompts into 512-tok MoE chunks.
        if produces_output {
            self.pp_prefill_streak = 0;
            self.pp_decode_burst = self.pp_stages;
            self.decode_due = true;
        } else if mixed {
            self.pp_prefill_streak += 1;
            if self.pp_prefill_streak >= self.pp_stages * 2 {
                self.pp_prefill_streak = 0;
                self.pp_decode_burst = self.pp_stages;
                self.decode_due = true;
            } else {
                self.decode_due = false;
            }
        } else {
            self.pp_prefill_streak = 0;
            self.pp_decode_burst = 0;
            self.decode_due = false;
        }
    }

    pub(super) fn prefill_budget(&self, configured: usize, mixed: bool) -> usize {
        if !mixed || self.pp_stages > 1 {
            return configured;
        }
        // Limit stalls without collapsing onto inefficient 512-token chunks at 2^k boundaries.
        const STALL_SECONDS: f64 = 0.200;
        const TILE_GRANULARITY: usize = 256;
        let predicted = self
            .seconds_per_token
            .map_or(512, |cost| (STALL_SECONDS / cost) as usize);
        let tiled = (predicted / TILE_GRANULARITY).max(2) * TILE_GRANULARITY;
        configured.min(tiled)
    }
}

impl ContinuousScheduler {
    pub(super) fn pp_prefill_tail_reserve(&self, budget: usize) -> (usize, bool) {
        const MAX_PP_TAIL_PACK_SEQS: usize = 8;
        const MAX_PP_TAIL_HOLD_BODY_TOKENS: usize = 160_000;
        const MAX_PP_TAIL_HOLD_STEPS: usize = 36;
        if self.policy.pp_stages() <= 1 || self.policy.pp_tail_hold_steps >= MAX_PP_TAIL_HOLD_STEPS
        {
            return (0, false);
        }
        let mut long_cnt = 0usize;
        let mut has_short = false;
        for s in &self.running {
            if !s.is_prefilling() {
                continue;
            }
            if s.req.prompt_tokens.len() > budget {
                long_cnt += 1;
            } else {
                has_short = true;
            }
        }
        if has_short || !(2..=MAX_PP_TAIL_PACK_SEQS).contains(&long_cnt) {
            return (0, false);
        }
        let raw = (budget / long_cnt).min(budget / 2).max(1);
        let res = if raw >= 64 { (raw / 64) * 64 } else { raw };
        let mut total_body_rem = 0usize;
        for s in &self.running {
            if !s.is_prefilling() {
                continue;
            }
            let left = s.req.prompt_tokens.len().saturating_sub(s.prompt_processed);
            if left > res && self.can_ensure_kv(s.req.id, s.prompt_processed, 1) {
                total_body_rem = total_body_rem.saturating_add(left - res);
            }
        }
        if total_body_rem == 0 || total_body_rem > MAX_PP_TAIL_HOLD_BODY_TOKENS {
            return (0, false);
        }
        (res, true)
    }

    pub(crate) fn observe_prefill(&mut self, tokens: usize, seconds: f64) {
        if tokens < 128 || !seconds.is_finite() || seconds <= 0.0 {
            return;
        }
        let cost = seconds / tokens as f64;
        let is_full_step = tokens >= 1024;
        match (
            self.policy.seconds_per_token,
            self.policy.cost_from_full_step,
        ) {
            (None, _) => {
                self.policy.seconds_per_token = Some(cost);
                self.policy.cost_from_full_step = is_full_step;
            }
            (Some(_), false) if is_full_step => {
                // Replace warmup / short-prompt seed immediately once a full-width prefill step
                // is measured so tiny-step overhead cannot trap mixed prefill at 512 tokens.
                self.policy.seconds_per_token = Some(cost);
                self.policy.cost_from_full_step = true;
            }
            (Some(previous), true) if !is_full_step => {
                // Keep small-chunk overhead from dragging down an established full-width estimate.
                self.policy.seconds_per_token = Some(previous * 0.90 + cost * 0.10);
            }
            (Some(previous), _) => {
                self.policy.seconds_per_token = Some(previous * 0.75 + cost * 0.25);
            }
        }
    }

    pub(super) fn supports_spec_request(req: &GenerateRequest) -> bool {
        req.lora_adapter.is_none() && req.sampling.top_logprobs <= crate::request::MAX_TOP_LOGPROBS
    }

    fn can_draft(&self, seq: &ActiveSequence) -> bool {
        if self.mtp_steps == 0
            || !seq.mtp_ready
            || seq.mtp_slot < 0
            || seq.mtp_slot as usize >= self.mtp_max_batch
            || !Self::supports_spec_request(&seq.req)
        {
            return false;
        }
        if let Some(mask) = &seq.req.token_mask {
            let prefix = self
                .detok_states
                .get(&seq.req.id)
                .map_or("", |d| d.decoded_text.as_str());
            if !mask.supports_spec_verify(prefix) {
                return false;
            }
        }
        let min_width = if self.dynamic_spec_enabled() {
            self.adaptive_spec.min_possible_k()
        } else {
            self.mtp_steps
        };
        seq.kv_len.saturating_add(min_width + 1) <= self.max_context
            && seq
                .req
                .sampling
                .max_tokens
                .saturating_sub(seq.generated_tokens.len())
                >= 2
    }

    /// Never preempt a partly ingested prompt just to make an optional interleaved step.
    pub(super) fn decoders_fit(&self) -> bool {
        self.running
            .iter()
            .filter(|s| !s.is_prefilling())
            .map(|s| self.extra_kv_blocks_needed(s.req.id, s.kv_len, 1))
            .sum::<usize>()
            <= self.kv_pool.free_blocks()
    }

    fn draft_width(&mut self, rows: &[usize]) -> Option<usize> {
        if rows.is_empty() || rows.len() > self.mtp_max_batch {
            return None;
        }
        let allowed = self.adaptive_spec.allowed_ks_for_rows(rows.len())?;
        let dynamic = self.dynamic_spec_enabled();
        let width = if dynamic {
            let ids: Vec<_> = rows.iter().map(|&i| self.running[i].req.id).collect();
            let context = rows
                .iter()
                .map(|&i| self.running[i].kv_len)
                .max()
                .unwrap_or(0);
            let logits = rows
                .iter()
                .any(|&i| !self.running[i].req.sampling.is_pure_greedy());
            let all_greedy = rows
                .iter()
                .all(|&i| self.running[i].req.sampling.is_greedy());
            if rows
                .iter()
                .any(|&i| self.running[i].req.token_mask.is_some())
            {
                self.adaptive_spec.active_k_for_batch_in(&ids, &allowed)
            } else if all_greedy {
                self.adaptive_spec.deterministic_width_in(&ids, &allowed)
            } else {
                self.adaptive_spec
                    .priced_width_in(&ids, context, logits, &allowed)
            }
        } else if allowed.contains(&self.mtp_steps) {
            self.mtp_steps
        } else {
            return None;
        };
        // Resource checks use the chosen geometry, not the configured maximum.
        // Try a legal narrower captured width before giving up a synchronized draft frontier;
        // NEVER emit a width outside `allowed` (Hard Zero-Eager Invariant).
        let candidates: Vec<usize> = if dynamic {
            let mut c = Vec::with_capacity(allowed.len());
            if allowed.contains(&width) {
                c.push(width);
            }
            for &k in &allowed {
                if k < width {
                    c.push(k);
                }
            }
            c
        } else {
            vec![width]
        };
        candidates.into_iter().find(|&k| {
            if k == 0 || self.free_gdn_slots.len() < rows.len() * (k + 1) {
                return false;
            }
            let mut available = self.kv_pool.free_blocks();
            for &idx in rows {
                let seq = &self.running[idx];
                if seq.kv_len.saturating_add(k + 1) > self.max_context {
                    return false;
                }
                let need = self.extra_kv_blocks_needed(seq.req.id, seq.kv_len, k + 1);
                if need > available {
                    return false;
                }
                available -= need;
            }
            true
        })
    }

    pub(super) fn next_decode(&mut self) -> Option<ScheduledWork> {
        let mut draft = Vec::new();
        let mut ordinary = Vec::new();
        for (idx, seq) in self.running.iter().enumerate() {
            if seq.is_prefilling() {
                continue;
            }
            if self.can_draft(seq) {
                draft.push(idx);
            } else {
                ordinary.push(idx);
            }
        }
        // Do not advance ordinary tokens on synchronized rows alongside an incompatible
        // request: that would irreversibly invalidate their draft state.
        if !ordinary.is_empty() && self.policy.ordinary_due {
            self.policy.ordinary_due = false;
            return self
                .build_decode_step(&ordinary)
                .map(ScheduledWork::Standard);
        }
        if let Some(k) = self.draft_width(&draft)
            && let Some(round) = self.build_mtp_round(&draft, k)
        {
            tracing::debug!(
                target: "onecat_engine::spec_round",
                seq_ids = ?round.seq_ids,
                active_k = k,
                "scheduled speculative decode round"
            );
            self.policy.ordinary_due = !ordinary.is_empty();
            return Some(ScheduledWork::MtpRound(round));
        }
        self.policy.ordinary_due = false;
        if !draft.is_empty() {
            ordinary.extend(draft);
            ordinary.sort_unstable();
        }
        self.build_decode_step(&ordinary)
            .map(ScheduledWork::Standard)
    }

    /// Zero-overhead debug trace of every scheduled batch boundary (`RUST_LOG=onecat_engine::step_batch=debug`),
    /// recording active sequence IDs, GDN slots, batch width, K, and `materialize_logits` without
    /// altering execution paths or allocating when disabled.
    pub(super) fn trace_scheduled_work(work: &ScheduledWork) {
        if !tracing::enabled!(target: "onecat_engine::step_batch", tracing::Level::DEBUG) {
            return;
        }
        match work {
            ScheduledWork::Standard(step) => {
                let seq_ids: Vec<u64> = step.seqs.iter().map(|s| s.seq_id).collect();
                let phase = if step.input.is_pure_decode {
                    "decode"
                } else {
                    "prefill"
                };
                let pure_greedy = step.seqs.iter().all(|s| s.sampling.is_pure_greedy());
                tracing::debug!(
                    target: "onecat_engine::step_batch",
                    phase,
                    batch_width = step.seqs.len(),
                    num_tokens = step.input.num_tokens,
                    seq_ids = ?seq_ids,
                    gdn_slots = ?step.input.state_slots,
                    materialize_logits = !pure_greedy,
                    "scheduled standard step"
                );
            }
            ScheduledWork::MtpRound(round) => {
                tracing::debug!(
                    target: "onecat_engine::step_batch",
                    phase = "mtp_schedule",
                    batch_width = round.seq_ids.len(),
                    k = round.round.mtp_steps,
                    seq_ids = ?round.seq_ids,
                    gdn_slots = ?round.round.state_slots,
                    materialize_logits = round.round.materialize_logits,
                    "scheduled mtp round"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use onecat_kv::PagedKvPool;
    use tokio::sync::mpsc;

    use super::*;
    use crate::request::{CancellationToken, SamplingParams};

    #[test]
    fn isolated_prompts_keep_their_budget_and_mixed_steps_respect_the_cap() {
        let mut policy = StepPolicy::default();
        assert_eq!(policy.prefill_budget(1024, true), 512);
        policy.seconds_per_token = Some(0.00018);
        assert_eq!(policy.prefill_budget(2048, true), 1024);
        assert_eq!(policy.prefill_budget(300, true), 300);
        // 256-aligned tiling avoids the 2x cliff at 2^k boundaries (0.200 / 0.00021 = 952 -> 768).
        policy.seconds_per_token = Some(0.00021);
        assert_eq!(policy.prefill_budget(4096, true), 768);
        policy.seconds_per_token = Some(0.01);
        assert_eq!(policy.prefill_budget(1024, true), 512);
        assert_eq!(policy.prefill_budget(32, true), 32);
        assert_eq!(policy.prefill_budget(1024, false), 1024);
    }

    #[test]
    fn full_width_prefill_observation_replaces_small_warmup_seed() {
        let kv = PagedKvPool::new(512, 16, false);
        let mut sched = ContinuousScheduler::new(kv, 8, 4, 4096, 8192, false, 0, 0, vec![63]);
        // Warmup small step (512 tokens @ 0.29 ms/tok -> 512 mixed budget).
        sched.observe_prefill(512, 0.148);
        assert_eq!(sched.policy.prefill_budget(4096, true), 512);
        // First full-width prefill (4096 tokens @ 0.175 ms/tok) replaces the warmup seed directly.
        sched.observe_prefill(4096, 0.718);
        assert_eq!(sched.policy.prefill_budget(4096, true), 1024);
        // Subsequent small tail step does not collapse the established full-width rate to 512.
        sched.observe_prefill(256, 0.070);
        assert!(sched.policy.prefill_budget(4096, true) >= 768);
    }

    #[test]
    fn pp_mode_keeps_full_chunk_budget_and_waves_prefill_before_decode_burst() {
        let mut policy = StepPolicy::default();
        policy.set_pp_stages(4);
        // Never collapses 4096-tok chunks to 512 in PP4 mixed phase.
        assert_eq!(policy.prefill_budget(4096, true), 4096);
        assert_eq!(policy.prefill_budget(4096, false), 4096);

        // Streams 8 intermediate chunks (2 full PP4 waves) before yielding a 4-round decode burst.
        for _ in 0..7 {
            policy.after_prefill(true, false);
            assert!(!policy.decode_due());
        }
        policy.after_prefill(true, false);
        for _ in 0..4 {
            assert!(policy.decode_due());
        }
        assert!(!policy.decode_due());

        // An output-producing chunk already drained the pipeline -> arms immediate 4-round burst.
        policy.after_prefill(false, true);
        for _ in 0..4 {
            assert!(policy.decode_due());
        }
        assert!(!policy.decode_due());
    }

    #[test]
    fn pp_prefill_tail_reserve_packs_eight_concurrent_16k_tails_together() {
        let kv = PagedKvPool::new(16384, 16, false);
        let mut sched = ContinuousScheduler::new(kv, 32, 32, 4096, 32768, false, 0, 0, vec![2]);
        sched.policy.set_pp_stages(4);
        let mut _rxs = Vec::new();
        for i in 0..8i32 {
            let mut prompt = vec![100 + i; 16384];
            prompt[0] = 1000 + i;
            let (tx, rx) = mpsc::unbounded_channel();
            _rxs.push(rx);
            sched.enqueue(GenerateRequest {
                lora_adapter: None,
                id: (i + 1) as u64,
                prompt_tokens: prompt,
                vision_images: Vec::new(),
                mrope_positions: None,
                mrope_position_delta: 0,
                sampling: SamplingParams {
                    max_tokens: 16,
                    ..SamplingParams::default()
                },
                token_mask: None,
                prefix_leader_id: None,
                cancel: CancellationToken::new(),
                tx,
            });
        }
        let mut output_steps = 0usize;
        let mut body_steps = 0usize;
        for _ in 0..40 {
            let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
                break;
            };
            let any_out = step.seqs.iter().any(|s| s.produces_output);
            if any_out {
                output_steps += 1;
                assert_eq!(
                    step.seqs.iter().filter(|s| s.produces_output).count(),
                    8,
                    "all 8 concurrent 16K prompts must finish in one packed 4096-tok tail step"
                );
                assert_eq!(step.input.num_tokens, 4096);
                break;
            } else {
                body_steps += 1;
                assert_eq!(step.input.num_tokens, 4096);
                for meta in &step.seqs {
                    if let Some(seq) = sched.running.iter_mut().find(|s| s.req.id == meta.seq_id) {
                        seq.prompt_processed += meta.chunk_tokens;
                    }
                }
            }
        }
        assert_eq!(body_steps, 31);
        assert_eq!(output_steps, 1);
    }

    #[test]
    fn pp_prefill_tail_reserve_never_starves_high_concurrency_or_staggered_arrivals() {
        // 1. 20 concurrent 16K prompts exceed MAX_PP_TAIL_PACK_SEQS (8): first prompt MUST emit
        //    its first token right after its own 4 prefill chunks (not held for all 20 prompts!).
        let kv = PagedKvPool::new(32768, 16, false);
        let mut sched = ContinuousScheduler::new(kv, 32, 32, 4096, 32768, false, 0, 0, vec![2]);
        sched.policy.set_pp_stages(4);
        let mut _rxs = Vec::new();
        for i in 0..20i32 {
            let mut prompt = vec![200 + i; 16384];
            prompt[0] = 2000 + i;
            let (tx, rx) = mpsc::unbounded_channel();
            _rxs.push(rx);
            sched.enqueue(GenerateRequest {
                lora_adapter: None,
                id: (i + 1) as u64,
                prompt_tokens: prompt,
                vision_images: Vec::new(),
                mrope_positions: None,
                mrope_position_delta: 0,
                sampling: SamplingParams {
                    max_tokens: 16,
                    ..SamplingParams::default()
                },
                token_mask: None,
                prefix_leader_id: None,
                cancel: CancellationToken::new(),
                tx,
            });
        }
        let mut first_out_step = None;
        for step_idx in 1..=8usize {
            let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
                break;
            };
            if step.seqs.iter().any(|s| s.produces_output) {
                first_out_step = Some(step_idx);
                break;
            }
            for meta in &step.seqs {
                if let Some(seq) = sched.running.iter_mut().find(|s| s.req.id == meta.seq_id) {
                    seq.prompt_processed += meta.chunk_tokens;
                }
            }
        }
        assert_eq!(
            first_out_step,
            Some(4),
            "at C=20, first 16K prompt must emit Token 1 on chunk 4 without tail-reserve starvation"
        );

        // 2. Staggered 16K arrivals at C=3..4 MUST flush parked tails within MAX_PP_TAIL_HOLD_STEPS.
        let kv2 = PagedKvPool::new(32768, 16, false);
        let mut sched2 = ContinuousScheduler::new(kv2, 32, 32, 4096, 32768, false, 0, 0, vec![2]);
        sched2.policy.set_pp_stages(4);
        let mut _rxs2 = Vec::new();
        let mut next_id = 1u64;
        let enqueue_one = |s: &mut ContinuousScheduler, rxs: &mut Vec<_>, id: u64| {
            let mut prompt = vec![300 + (id as i32); 16384];
            prompt[0] = 3000 + (id as i32);
            let (tx, rx) = mpsc::unbounded_channel();
            rxs.push(rx);
            s.enqueue(GenerateRequest {
                lora_adapter: None,
                id,
                prompt_tokens: prompt,
                vision_images: Vec::new(),
                mrope_positions: None,
                mrope_position_delta: 0,
                sampling: SamplingParams {
                    max_tokens: 16,
                    ..SamplingParams::default()
                },
                token_mask: None,
                prefix_leader_id: None,
                cancel: CancellationToken::new(),
                tx,
            });
        };
        for _ in 0..3 {
            enqueue_one(&mut sched2, &mut _rxs2, next_id);
            next_id += 1;
        }
        let mut released_at = None;
        for step_idx in 1..=45usize {
            // Keep trickling a new 16K prompt every 6 steps while staying <= 8 concurrent.
            if step_idx % 6 == 0 && sched2.running.len() < 8 {
                enqueue_one(&mut sched2, &mut _rxs2, next_id);
                next_id += 1;
            }
            let Some(ScheduledWork::Standard(step)) = sched2.schedule_next() else {
                break;
            };
            if step.seqs.iter().any(|s| s.produces_output) {
                released_at = Some(step_idx);
                break;
            }
            for meta in &step.seqs {
                if let Some(seq) = sched2.running.iter_mut().find(|s| s.req.id == meta.seq_id) {
                    seq.prompt_processed += meta.chunk_tokens;
                }
            }
        }
        assert!(
            released_at.is_some_and(|s| s <= 42),
            "staggered long arrivals must never starve parked tails indefinitely (got {released_at:?})"
        );
    }

    #[test]
    fn supports_spec_request_accepts_top_k_gt_64_without_batch_split() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let req = GenerateRequest {
            lora_adapter: None,
            id: 1,
            prompt_tokens: vec![1, 2, 3],
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                temperature: 0.7,
                top_k: 128,
                top_p: 0.95,
                min_p: 0.05,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            cancel: CancellationToken::new(),
            tx,
        };
        assert!(ContinuousScheduler::supports_spec_request(&req));
    }
}
