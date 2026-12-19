// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Symmetric Main-Path -> Mini-PD Prefill Lane Demotion (`RSI-0071`).
//
// When a >= 4 long-prompt burst coalesces onto the 80-SM Main Path, Request 0 finishes prefill
// at full 80-SM speed (preserving fast first-stream TTFT). The moment Request 0 enters Decode
// (or a short prompt arrives in `waiting`), remaining multi-chunk (`> prefill_chunk`) pure-text
// prefillers are demoted cleanly into `self.lane.jobs` — preserving all `prompt_processed`
// progress, KV blocks, GDN/MTP slots, and checkpoint targets — so active decoders run stall-free
// on the complementary SM partition while remaining long prefills progress on the hardware-disjoint
// Restricted Lane (and automatically accelerate back to 80-SM Full Lane once decoders drain).

use onecat_plan::PrefillLanePlan;

use crate::request::GenerateRequest;

use super::lane::{LaneJob, MIN_LANE_CHUNK_TOKENS};
use super::{ActiveSequence, ContinuousScheduler};

impl ContinuousScheduler {
    /// Where the lane hands a prompt over to the Main Path: the replay boundary, or a shared-prefix
    /// fork less than one lane chunk before it. The lane cannot run the short piece between both,
    /// so it would skip the fork checkpoint; the Main Path has no minimum and finishes the rest.
    pub(super) fn target_lane_tokens_for(
        &self,
        prompt_len: usize,
        computed: usize,
        targets: &[usize],
        periodic: &[usize],
    ) -> usize {
        let bs = self.kv_pool.block_size().max(1);
        let replay_end = ((prompt_len.saturating_sub(1)) / bs) * bs;
        if self.hybrid_cache.is_none() || replay_end <= computed {
            return prompt_len.saturating_sub(1);
        }
        targets
            .iter()
            .copied()
            .find(|&t| {
                t < replay_end
                    && replay_end - t < MIN_LANE_CHUNK_TOKENS
                    && t >= computed.saturating_add(MIN_LANE_CHUNK_TOKENS)
                    && periodic.binary_search(&t).is_err()
            })
            .unwrap_or(replay_end)
    }

    #[inline]
    fn is_pure_text_lane_candidate(req: &GenerateRequest) -> bool {
        !req.cancel.is_cancelled()
            && !req.tx.is_closed()
            && req.sampling.max_tokens > 0
            && req.vision_images.is_empty()
            && req.mrope_positions.is_none()
            && req.lora_adapter.as_ref().is_none_or(|a| a.slot_id() < 0)
    }

    #[inline]
    fn seq_is_lane_demotable(&self, seq: &ActiveSequence, plan: &PrefillLanePlan) -> bool {
        if !seq.is_prefilling() || !Self::is_pure_text_lane_candidate(&seq.req) {
            return false;
        }
        let prompt_len = seq.req.prompt_tokens.len();
        if prompt_len < 2 || !plan.should_offload(prompt_len) {
            return false;
        }
        let target = self.target_lane_tokens_for(
            prompt_len,
            seq.prompt_processed,
            &seq.checkpoint_targets,
            &seq.periodic_checkpoints,
        );
        let remaining_lane = target.saturating_sub(seq.prompt_processed);
        remaining_lane >= plan.min_prompt_tokens
    }

    /// Returns `true` when at least one non-cancelled short prompt (`< plan.min_prompt_tokens`)
    /// is queued in `waiting` and needs immediate Main Path execution.
    pub fn has_waiting_short_prompt(&self) -> bool {
        let Some(plan) = self.lane.plan.as_ref().filter(|p| p.enabled) else {
            return false;
        };
        self.waiting.iter().any(|w| {
            !w.req.cancel.is_cancelled()
                && !w.req.tx.is_closed()
                && w.req.sampling.max_tokens > 0
                && w.req.prompt_tokens.len() < plan.min_prompt_tokens
                && !self.is_waiting_on_prefix_leader(w)
        })
    }

    /// Fast O(`running.len()`) check used by the coordinator loop so `pump_prefill_lane` wakes
    /// immediately when an active decoder (or waiting short prompt) can offload long prefillers
    /// (`>= min_prompt_tokens`) from `self.running` onto the Mini-PD Prefill Lane.
    pub fn has_demotable_long_prefill(&self) -> bool {
        let Some(plan) = self.lane.plan.as_ref().filter(|p| p.enabled) else {
            return false;
        };
        if !self.pending_hicache_prefetch.is_empty() {
            return false;
        }
        let has_decoders = self.running.iter().any(|s| !s.is_prefilling());
        let has_short = self.has_waiting_short_prompt();
        if !has_decoders && !has_short {
            return false;
        }
        let lane_has_room = self.lane.jobs.len() < plan.max_concurrent_jobs;
        self.running.iter().any(|seq| {
            self.seq_is_lane_demotable(seq, plan)
                && (lane_has_room || (has_decoders && seq.prompt_processed == 0))
        })
    }

    /// Prevents `admit_waiting()` from pulling queued multi-chunk pure-text cold prompts back
    /// onto the Main Path while active decoders are decoding alongside an active Mini-PD lane.
    ///
    /// Deadlock-free: immediately returns `false` once either all active decoders finish or the
    /// Prefill Lane drains (`lane_active_jobs() == 0`), and never holds short, warm-prefix,
    /// multimodal, or LoRA requests.
    pub(super) fn should_hold_long_waiting_for_lane(&self, req: &GenerateRequest) -> bool {
        let Some(plan) = self.lane.plan.as_ref().filter(|p| p.enabled) else {
            return false;
        };
        if !self.has_active_lane_jobs() || !self.running.iter().any(|s| !s.is_prefilling()) {
            return false;
        }
        let prompt_len = req.prompt_tokens.len();
        if prompt_len < 2
            || !plan.should_offload(prompt_len)
            || !Self::is_pure_text_lane_candidate(req)
        {
            return false;
        }
        let bs = self.kv_pool.block_size().max(1);
        let cached_toks = if !self.allow_prefix_reuse {
            0
        } else if self.kv_pool.has_hicache() {
            let m =
                self.peek_resident_with_l2(&req.prompt_tokens, &req.vision_images, req.lora_hash());
            if m.l2_blocks > 0 {
                return false;
            }
            self.peek_matched_prefix_blocks(&m.hashes[..m.l1_blocks])
                .saturating_mul(bs)
        } else {
            let res =
                self.peek_resident_hashes(&req.prompt_tokens, &req.vision_images, req.lora_hash());
            self.peek_matched_prefix_blocks(&res).saturating_mul(bs)
        };
        let remaining = prompt_len.saturating_sub(cached_toks);
        remaining >= plan.min_prompt_tokens
    }

    /// Symmetrically demotes long pure-text prefilling sequences (`>= min_prompt_tokens`) from
    /// `self.running` into `self.lane.jobs` whenever active decoders or waiting short prompts need
    /// a stall-free Main Path (`RSI-0071`, `RSI-0021`). Returns the number moved onto `lane.jobs`.
    pub fn demote_running_long_prefills_to_lane(&mut self) -> usize {
        let Some(plan) = self.lane.plan.as_ref().filter(|p| p.enabled).cloned() else {
            return 0;
        };
        if !self.pending_hicache_prefetch.is_empty() {
            return 0;
        }
        let active_decoders = self.running.iter().filter(|s| !s.is_prefilling()).count();
        let has_short = self.has_waiting_short_prompt();
        if active_decoders == 0 && !has_short {
            return 0;
        }

        let bs = self.kv_pool.block_size().max(1);
        let short_headroom = if has_short {
            self.waiting
                .iter()
                .filter(|w| {
                    !w.req.cancel.is_cancelled()
                        && !w.req.tx.is_closed()
                        && w.req.prompt_tokens.len() < plan.min_prompt_tokens
                })
                .map(|w| {
                    w.req
                        .prompt_tokens
                        .len()
                        .min(self.prefill_chunk)
                        .div_ceil(bs)
                })
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let headroom_blocks = active_decoders.saturating_add(short_headroom);

        let mut moved_to_lane = 0usize;
        let mut idx = 0usize;
        while idx < self.running.len() {
            if !self.seq_is_lane_demotable(&self.running[idx], &plan) {
                idx += 1;
                continue;
            }
            if self.lane.jobs.len() < plan.max_concurrent_jobs {
                let seq_id = self.running[idx].req.id;
                let start = self.running[idx].prompt_processed;
                let prompt_len = self.running[idx].req.prompt_tokens.len();
                let need_tokens = prompt_len.saturating_sub(start);
                let extra_blocks = self.extra_kv_blocks_needed(seq_id, start, need_tokens);
                // `seq_id` is in `self.running`, so `pending_running_prefill_blocks()` already
                // includes its own `extra_blocks`; exclude it to avoid double-counting.
                let pending_other = self
                    .pending_running_prefill_blocks()
                    .saturating_sub(extra_blocks);
                let raw_free = self.kv_pool.free_blocks();
                let free_after_others = raw_free.saturating_sub(pending_other);
                let non_evictable_free = raw_free
                    .saturating_sub(self.kv_pool.radix_evictable_blocks())
                    .saturating_sub(pending_other);
                let kv_ok = extra_blocks.saturating_add(headroom_blocks) <= free_after_others
                    && (!self.kv_pool.has_hicache() || extra_blocks <= non_evictable_free);
                if kv_ok && self.ensure_kv_slots(seq_id, start, need_tokens).is_ok() {
                    let seq = self.running.remove(idx);
                    let target_lane_tokens = self.target_lane_tokens_for(
                        prompt_len,
                        seq.prompt_processed,
                        &seq.checkpoint_targets,
                        &seq.periodic_checkpoints,
                    );
                    self.lane.jobs.push(LaneJob {
                        req: seq.req,
                        gdn_slot: seq.gdn_slot,
                        mtp_slot: seq.mtp_slot,
                        needs_gdn_reset: seq.needs_gdn_reset,
                        pending_gdn_restore: seq.pending_gdn_restore,
                        in_flight_pin_hash: None,
                        in_flight_gdn_save: None,
                        checkpoint_targets: seq.checkpoint_targets,
                        periodic_checkpoints: seq.periodic_checkpoints,
                        computed_tokens: seq.prompt_processed,
                        target_lane_tokens,
                        preempted_generated_tokens: seq.generated_tokens,
                        in_flight: false,
                    });
                    moved_to_lane += 1;
                    continue;
                }
            }
            // When the lane is already saturated with `max_concurrent_jobs` and an active decoder
            // is running, return untouched (`prompt_processed == 0`) overflow long prefillers to
            // `waiting` so they do not force 200ms mixed-mode stalls on the Main Path.
            if active_decoders > 0
                && self.lane.jobs.len() >= plan.max_concurrent_jobs
                && self.running[idx].prompt_processed == 0
            {
                self.preempt_running_at(idx);
                continue;
            }
            idx += 1;
        }
        moved_to_lane
    }

    #[inline]
    pub(super) fn pick_next_lane_job_idx(&mut self) -> Option<usize> {
        let n = self.lane.jobs.len();
        if n == 0 {
            return None;
        }
        let all_single_chunk = self
            .lane
            .jobs
            .iter()
            .all(|j| j.target_lane_tokens <= self.prefill_chunk);
        if all_single_chunk {
            (0..n).find(|&i| {
                let j = &self.lane.jobs[i];
                !j.in_flight && j.computed_tokens < j.target_lane_tokens
            })
        } else {
            let idx = (0..n)
                .map(|off| (self.lane.rr_cursor + off) % n)
                .find(|&i| {
                    let j = &self.lane.jobs[i];
                    !j.in_flight && j.computed_tokens < j.target_lane_tokens
                })?;
            self.lane.rr_cursor = (idx + 1) % n;
            Some(idx)
        }
    }

    #[inline]
    pub(super) fn has_held_ready_lane_job(&self) -> bool {
        self.lane
            .jobs
            .iter()
            .any(|j| !j.in_flight && j.computed_tokens >= j.target_lane_tokens)
    }

    #[inline]
    fn has_unfinished_single_chunk_lane_job(&self, exclude: Option<usize>) -> bool {
        self.lane.jobs.iter().enumerate().any(|(i, j)| {
            exclude != Some(i)
                && !j.req.cancel.is_cancelled()
                && !j.req.tx.is_closed()
                && j.computed_tokens < j.target_lane_tokens
                && j.target_lane_tokens <= self.prefill_chunk
        })
    }

    /// Holds a completed single-chunk (`<= prefill_chunk`) lane job briefly while Main Path is
    /// completely idle (`running.is_empty()`), no short prompt is waiting, and sibling single-chunk
    /// jobs in the same burst are still finishing at Full 80-SM lane speed, so the tail wave
    /// promotes together for full-width decode without forcing repeated 48/32 SM drops (`RSI-0021`).
    pub(super) fn should_hold_ready_lane_wave(&self, pos: usize) -> bool {
        self.running.is_empty()
            && !self.has_waiting_short_prompt()
            && self.lane.jobs[pos].target_lane_tokens <= self.prefill_chunk
            && self.has_unfinished_single_chunk_lane_job(Some(pos))
    }

    pub(super) fn promote_all_ready_lane_jobs(&mut self) -> usize {
        let mut promoted = 0usize;
        let mut idx = 0usize;
        while idx < self.lane.jobs.len() {
            let ready = !self.lane.jobs[idx].in_flight
                && self.lane.jobs[idx].computed_tokens >= self.lane.jobs[idx].target_lane_tokens;
            if ready {
                let job = self.remove_lane_job_at(idx);
                self.promote_lane_job_to_running(job);
                promoted += 1;
            } else {
                idx += 1;
            }
        }
        promoted
    }

    /// Zero-strand guarantee: immediately promotes all held ready single-chunk lane jobs into
    /// `self.running` whenever Main Path becomes active, a short prompt arrives, or the final
    /// unfinished sibling completes or cancels.
    pub fn flush_ready_lane_jobs_if_needed(&mut self) -> usize {
        if !self.has_held_ready_lane_job() {
            return 0;
        }
        let can_keep_holding = self.running.is_empty()
            && !self.has_waiting_short_prompt()
            && self.has_unfinished_single_chunk_lane_job(None);
        if can_keep_holding {
            return 0;
        }
        self.promote_all_ready_lane_jobs()
    }
}

#[cfg(test)]
mod tests {
    use onecat_kv::PagedKvPool;
    use onecat_plan::{PrefillLanePlan, PrefillLaneTier};
    use tokenizers::Tokenizer;
    use tokio::sync::mpsc;

    use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
    use crate::scheduler::{ContinuousScheduler, ScheduledWork};

    const GIB: u64 = 1024 * 1024 * 1024;

    fn test_tokenizer() -> Tokenizer {
        let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
            entries.join(",")
        );
        Tokenizer::from_bytes(json.as_bytes()).unwrap()
    }

    fn make_req(
        id: u64,
        prompt: Vec<i32>,
        max_tokens: usize,
    ) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (
            GenerateRequest {
                lora_adapter: None,
                id,
                prompt_tokens: prompt,
                vision_images: Vec::new(),
                mrope_positions: None,
                mrope_position_delta: 0,
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens,
                    ..SamplingParams::default()
                },
                token_mask: None,
                prefix_leader_id: None,
                cancel: CancellationToken::new(),
                tx,
            },
            rx,
        )
    }

    fn lane_plan_4k() -> PrefillLanePlan {
        let mut plan = PrefillLanePlan::resolve(80, 7, 0, 20 * GIB, 4, true, 8, true);
        plan.chunk_full = 4096;
        plan.chunk_restricted = 512;
        plan
    }

    #[test]
    fn rsi0071_c4_long_burst_demotes_remaining_prefills_on_first_decode_and_batches_tail_3() {
        let tok = test_tokenizer();
        let kv = PagedKvPool::new(8192, 16, false);
        let mut sched = ContinuousScheduler::new(kv, 16, 8, 4096, 65_536, false, 0, 0, vec![63])
            .with_prefill_lane(lane_plan_4k());
        let mut _keep = Vec::new();

        for id in 1..=4u64 {
            let (req, rx) = make_req(id, vec![(id as i32) + 1; 16_384], 4);
            sched.enqueue(req);
            _keep.push(rx);
        }
        // Burst >= 4 coalesces onto 80-SM Main Path initially.
        assert_eq!(sched.try_admit_to_lane(), 0);
        assert!(!sched.has_demotable_long_prefill());

        // Prefill req 1 to completion (4 chunks x 4096 = 16384) at full Main Path speed.
        for _ in 0..4 {
            let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
                panic!("expected prefill step");
            };
            assert!(!step.input.is_pure_decode);
            let sampled = vec![7i32; step.seqs.len()];
            sched.commit_step(&step, &sampled, &tok);
        }

        // Req 1 is now decoding while reqs 2..=4 still have 16383 > 4096 tokens -> demote!
        assert!(sched.has_demotable_long_prefill());
        assert_eq!(sched.demote_running_long_prefills_to_lane(), 3);
        assert_eq!(sched.running_count(), 1);
        assert_eq!(sched.lane_active_jobs(), 3);

        // Req 1 finishes all remaining decode steps cleanly with ZERO mixed-mode prefill stalls!
        for _ in 0..3 {
            let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
                panic!("expected pure decode step");
            };
            assert!(step.input.is_pure_decode);
            assert_eq!(step.seqs.len(), 1);
            let sampled = vec![7i32; step.seqs.len()];
            sched.commit_step(&step, &sampled, &tok);
        }
        assert_eq!(sched.running_count(), 0);
        assert_eq!(sched.lane_active_jobs(), 3);

        // Reqs 2..=4 finish in round-robin on Full Lane and promote together for B=3 decode!
        while let Some(task) = sched.next_lane_chunk(PrefillLaneTier::Full) {
            let _ = sched.complete_lane_chunk(task.req_id, task.next_computed_tokens);
        }
        assert_eq!(sched.lane_active_jobs(), 0);
        assert_eq!(sched.running_count(), 3);
        let ScheduledWork::Standard(handoff) = sched.schedule_next().unwrap() else {
            panic!("expected 3-seq 1-token handoff prefill");
        };
        assert_eq!(handoff.seqs.len(), 3);
        sched.commit_step(&handoff, &[7, 7, 7], &tok);

        let ScheduledWork::Standard(dec3) = sched.schedule_next().unwrap() else {
            panic!("expected B=3 pure decode batch");
        };
        assert!(dec3.input.is_pure_decode);
        assert_eq!(dec3.seqs.len(), 3);
    }

    #[test]
    fn rsi0021_c8_4096_demotes_to_minipd_coalesces_tail_wave_and_flushes_on_short_or_cancel() {
        let tok = test_tokenizer();
        let kv = PagedKvPool::new(4096, 16, false);
        let mut plan = lane_plan_4k();
        plan.max_concurrent_jobs = 8;
        plan.chunk_restricted = 2048;
        let mut sched = ContinuousScheduler::new(kv, 32, 16, 4096, 16_384, false, 0, 0, vec![63])
            .with_prefill_lane(plan);
        let mut _keep = Vec::new();

        for id in 1..=8u64 {
            let (req, rx) = make_req(id, vec![(id as i32) + 1; 4096], 3);
            sched.enqueue(req);
            _keep.push(rx);
        }
        assert_eq!(sched.try_admit_to_lane(), 0);
        // Step 1 finishes req 1 (4096) on 80-SM Main Path -> req 1 enters decode!
        let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
            panic!("expected prefill step");
        };
        sched.commit_step(&step, &[7; 1], &tok);

        // Reqs 2..=8 (7 single-chunk 4096 prompts) demote immediately onto the Mini-PD lane so
        // req 1 streams stall-free on Main Path with zero 720ms prefill freezes.
        assert!(sched.has_demotable_long_prefill());
        assert_eq!(sched.demote_running_long_prefills_to_lane(), 7);
        assert_eq!(sched.running_count(), 1);
        assert_eq!(sched.lane_active_jobs(), 7);

        // While req 1 decodes, FIFO single-chunk Restricted progress stays on req 2 (2048 tokens).
        let c1 = sched.next_lane_chunk(PrefillLaneTier::Restricted).unwrap();
        assert_eq!(c1.req_id, 2);
        assert_eq!(c1.input.step.num_tokens, 2048);
        assert!(!sched.complete_lane_chunk(c1.req_id, c1.next_computed_tokens));

        // Req 1 finishes all remaining decode steps cleanly with zero mixed-mode prefill steps.
        for _ in 0..2 {
            let ScheduledWork::Standard(dec) = sched.schedule_next().unwrap() else {
                panic!("expected pure decode step");
            };
            assert!(dec.input.is_pure_decode);
            assert_eq!(dec.seqs.len(), 1);
            sched.commit_step(&dec, &[7], &tok);
        }
        assert_eq!(sched.running_count(), 0);
        // Must NOT yank active lane jobs back to Main Path via coalesce_lane_burst_to_main.
        assert_eq!(sched.try_admit_to_lane(), 0);
        assert_eq!(sched.lane_active_jobs(), 7);

        // Full 80-SM wave: reqs 2..=7 hold ready after finishing; req 8 triggers unified promotion
        // of all 7 tail streams into `running` for full-width decode!
        for expected_id in 2..=7u64 {
            let task = sched.next_lane_chunk(PrefillLaneTier::Full).unwrap();
            assert_eq!(task.req_id, expected_id);
            assert!(!sched.complete_lane_chunk(task.req_id, task.next_computed_tokens));
            assert_eq!(sched.running_count(), 0);
        }
        // Waiting arrival must not starve held ready wave jobs.
        let (late_req, late_rx) = make_req(99, vec![9; 4096], 2);
        _keep.push(late_rx);
        sched.enqueue(late_req);
        assert_eq!(sched.try_admit_to_lane(), 0);

        let last = sched.next_lane_chunk(PrefillLaneTier::Full).unwrap();
        assert_eq!(last.req_id, 8);
        assert!(sched.complete_lane_chunk(last.req_id, last.next_computed_tokens));
        assert_eq!(sched.lane_active_jobs(), 0);
        assert_eq!(sched.running_count(), 7);

        // Zero-strand checks: short prompt arrival and cancellation immediately flush held jobs.
        let kv2 = PagedKvPool::new(2048, 16, false);
        let mut sched2 = ContinuousScheduler::new(kv2, 16, 8, 4096, 16_384, false, 0, 0, vec![63])
            .with_prefill_lane(lane_plan_4k());
        let (r1, rx1) = make_req(1, vec![2; 4096], 2);
        let (r2, rx2) = make_req(2, vec![3; 4096], 2);
        let cancel2 = r2.cancel.clone();
        _keep.push(rx1);
        _keep.push(rx2);
        sched2.enqueue(r1);
        sched2.enqueue(r2);
        assert_eq!(sched2.try_admit_to_lane(), 2);
        let t1 = sched2.next_lane_chunk(PrefillLaneTier::Full).unwrap();
        assert!(!sched2.complete_lane_chunk(t1.req_id, t1.next_computed_tokens));
        assert_eq!(sched2.running_count(), 0);
        // Cancel sibling r2 -> cancel_idle_lane_jobs + flush promotes ready r1 immediately!
        cancel2.cancel();
        assert_eq!(sched2.cancel_idle_lane_jobs(), 1);
        assert_eq!(sched2.flush_ready_lane_jobs_if_needed(), 1);
        assert_eq!(sched2.running_count(), 1);
        assert_eq!(sched2.lane_active_jobs(), 0);
    }

    #[test]
    fn rsi0071_c6_overflow_holds_long_waiting_while_admitting_short_prompts_immediately() {
        let tok = test_tokenizer();
        let kv = PagedKvPool::new(16_384, 16, false);
        let mut sched = ContinuousScheduler::new(kv, 16, 8, 4096, 65_536, false, 0, 0, vec![63])
            .with_prefill_lane(lane_plan_4k());
        let mut _keep = Vec::new();

        for id in 1..=6u64 {
            let (req, rx) = make_req(id, vec![(id as i32) + 1; 16_384], 4);
            sched.enqueue(req);
            _keep.push(rx);
        }
        assert_eq!(sched.try_admit_to_lane(), 0);
        for _ in 0..4 {
            let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
                panic!("expected prefill step");
            };
            let sampled = vec![7i32; step.seqs.len()];
            sched.commit_step(&step, &sampled, &tok);
        }

        // Req 1 decodes, reqs 2..=5 fill 4 lane jobs, untouched req 6 preempts cleanly to waiting.
        assert_eq!(sched.demote_running_long_prefills_to_lane(), 4);
        assert_eq!(sched.running_count(), 1);
        assert_eq!(sched.lane_active_jobs(), 4);
        assert_eq!(sched.waiting_count(), 1);

        // Waiting long req 6 stays held out of Main Path while req 1 decodes, whereas a new short
        // prompt is admitted onto Main Path immediately!
        let (short_req, short_rx) = make_req(99, vec![5; 128], 2);
        sched.enqueue(short_req);
        _keep.push(short_rx);
        assert!(sched.has_waiting_short_prompt());
        let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
            panic!("expected short prompt prefill on Main Path");
        };
        assert_eq!(step.seqs.len(), 1);
        assert_eq!(step.seqs[0].seq_id, 99);
        assert_eq!(sched.waiting_count(), 1);
    }

    #[test]
    fn rsi0071_tight_kv_never_starves_active_decoder_during_demotion() {
        let tok = test_tokenizer();
        // 1100 blocks = 17,600 tokens: fits 1 x 16,384 prompt + decode, NOT 2 x 16,384!
        let kv = PagedKvPool::new(1100, 16, false);
        let mut sched = ContinuousScheduler::new(kv, 16, 4, 4096, 32_768, false, 0, 0, vec![63])
            .with_prefill_lane(lane_plan_4k());
        let mut _keep = Vec::new();

        for id in 1..=2u64 {
            let (req, rx) = make_req(id, vec![(id as i32) + 1; 16_384], 4);
            sched.enqueue(req);
            _keep.push(rx);
        }
        for _ in 0..4 {
            let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
                panic!("expected prefill step");
            };
            let sampled = vec![7i32; step.seqs.len()];
            sched.commit_step(&step, &sampled, &tok);
        }
        // Tight KV refuses lane pre-allocation so active decoder retains KV headroom (RSI-0065).
        assert_eq!(sched.demote_running_long_prefills_to_lane(), 0);
        assert_eq!(sched.lane_active_jobs(), 0);
    }

    #[test]
    fn rsi0084_c4_demotion_does_not_double_count_self_pending_kv_blocks() {
        let tok = test_tokenizer();
        // Exact scaled geometry of 27B TP4 C4x131072 in 40,866 KV blocks:
        // 4 x 16,384 prompts = 4 x 1,024 = 4,096 blocks in 5,108 total blocks (1,012 headroom).
        // Under double-counting, after seq 1 finishes (raw_free = 4,084, pending = 3,072),
        // effective_free = 1,012 < 1,024 + 1 so remaining prefillers failed `kv_ok`!
        let kv = PagedKvPool::new(5108, 16, false);
        let mut sched = ContinuousScheduler::new(kv, 16, 8, 4096, 65_536, false, 0, 0, vec![63])
            .with_prefill_lane(lane_plan_4k());
        let mut _keep = Vec::new();

        for id in 1..=4u64 {
            let (req, rx) = make_req(id, vec![(id as i32) + 1; 16_384], 4);
            sched.enqueue(req);
            _keep.push(rx);
        }
        assert_eq!(sched.try_admit_to_lane(), 0);

        for _ in 0..4 {
            let ScheduledWork::Standard(step) = sched.schedule_next().unwrap() else {
                panic!("expected prefill step");
            };
            let sampled = vec![7i32; step.seqs.len()];
            sched.commit_step(&step, &sampled, &tok);
        }

        // All 3 remaining prefillers fit alongside the active decoder and MUST demote in one pass.
        assert_eq!(sched.demote_running_long_prefills_to_lane(), 3);
        assert_eq!(sched.running_count(), 1);
        assert_eq!(sched.lane_active_jobs(), 3);
        assert!(sched.kv_blocks_free() >= 1000);
    }

    #[test]
    fn rsi0084_next_lane_chunk_requeues_job_with_missing_kv_instead_of_livelocking() {
        let kv = PagedKvPool::new(4096, 16, false);
        let mut sched = ContinuousScheduler::new(kv, 16, 8, 4096, 65_536, false, 0, 0, vec![63])
            .with_prefill_lane(lane_plan_4k());
        let (req1, _rx1) = make_req(11, vec![3; 16_384], 2);
        let (req2, _rx2) = make_req(12, vec![4; 16_384], 2);
        sched.enqueue(req1);
        sched.enqueue(req2);
        assert_eq!(sched.try_admit_to_lane(), 2);

        // Simulate an externally freed KV block table for seq 11 (the exact livelock failure mode).
        sched.kv_pool.free_sequence(11);

        // `next_lane_chunk` must NOT silently spin on seq 11: it requeues seq 11 back to
        // `waiting` for Main Path recovery and immediately dispatches healthy seq 12.
        let task = sched
            .next_lane_chunk(PrefillLaneTier::Full)
            .expect("healthy seq 12 should still be dispatched");
        assert_eq!(task.req_id, 12);
        assert_eq!(sched.lane_active_jobs(), 1);
        assert_eq!(sched.waiting_count(), 1);
        assert!(sched.has_work());
    }
}
