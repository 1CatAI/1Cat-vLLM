// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Same-GPU Mini-PD Aging-SRPT & Slim-Pipeline Scheduling Policy.

use std::time::Instant;

use super::lane::LaneJob;

/// Anti-starvation aging half-life for multi-chunk Prefill Lane jobs: every 8 seconds spent
/// waiting halves a job's effective remaining token count so short long-prompts (`4K/8K`)
/// finish continuously and enter batched Decode immediately while `64K/128K` prompts can never
/// starve under continuous arrivals.
pub(super) const LANE_SRPT_AGING_SECS: f64 = 8.0;

/// Maximum multi-chunk lane jobs concurrently pinned under KV pressure (`kv_util > 0.65`),
/// preventing idle jobs #3..#N from pre-locking KV/GDN blocks before they begin computing.
pub(super) const SLIM_MULTI_CHUNK_PIPELINE_CAP: usize = 2;

/// KV utilization threshold above which new multi-chunk lane admissions from `waiting`
/// throttle to `SLIM_MULTI_CHUNK_PIPELINE_CAP` while keeping single-chunk waves unrestricted.
pub(super) const SLIM_PIPELINE_KV_UTIL_THRESHOLD: f64 = 0.65;

/// Computes the aging-adjusted remaining token score (smaller = higher priority).
#[inline]
pub(super) fn effective_remaining_score(remaining_tokens: usize, wait_secs: f64) -> f64 {
    let rem = remaining_tokens.max(1) as f64;
    let age_factor = 1.0 + wait_secs.max(0.0) / LANE_SRPT_AGING_SECS;
    rem / age_factor
}

/// Selects the next idle lane job to dispatch:
/// - Single-chunk waves (`all target_lane_tokens <= prefill_chunk`) keep FIFO order so
///   `should_hold_ready_lane_wave` coalesces tail waves cleanly (`RSI-0021`).
/// - Multi-chunk workloads use **Aging-SRPT**: pick the idle job minimizing
///   `remaining / (1 + wait_secs / 8.0)`, breaking ties by highest `computed_tokens`
///   (continuously finish an in-progress job instead of Round-Robin lockstep!) and earliest
///   admission timestamp.
pub(super) fn select_next_lane_job(
    jobs: &[LaneJob],
    prefill_chunk: usize,
    now: Instant,
) -> Option<usize> {
    if jobs.is_empty() {
        return None;
    }
    let all_single_chunk = jobs.iter().all(|j| j.target_lane_tokens <= prefill_chunk);
    if all_single_chunk {
        return jobs
            .iter()
            .position(|j| !j.in_flight && j.computed_tokens < j.target_lane_tokens);
    }

    let mut best: Option<(usize, f64, usize, Instant)> = None;
    for (idx, job) in jobs.iter().enumerate() {
        if job.in_flight || job.computed_tokens >= job.target_lane_tokens {
            continue;
        }
        let rem = job.target_lane_tokens.saturating_sub(job.computed_tokens);
        let wait_secs = now.saturating_duration_since(job.enqueued_at).as_secs_f64();
        let score = effective_remaining_score(rem, wait_secs);
        let is_better = match best {
            None => true,
            Some((_, best_score, best_computed, best_enq)) => {
                // Compare with 1e-6 epsilon so identical-length equal-age siblings fall through
                // cleanly to the progress (`computed_tokens`) and FIFO tie-breakers.
                if (score - best_score).abs() > 1e-6 {
                    score < best_score
                } else if job.computed_tokens != best_computed {
                    job.computed_tokens > best_computed
                } else {
                    job.enqueued_at < best_enq
                }
            }
        };
        if is_better {
            best = Some((idx, score, job.computed_tokens, job.enqueued_at));
        }
    }
    best.map(|(idx, _, _, _)| idx)
}

/// Picks the index of the eligible waiting candidate with the lowest Aging-SRPT score
/// (`prompt_len / (1 + wait_secs / 8.0)`), preserving FIFO on equal-length bursts.
pub(super) fn select_waiting_lane_candidate<F>(
    waiting: impl IntoIterator<Item = (usize, usize, Instant)>,
    now: Instant,
    mut eligible: F,
) -> Option<usize>
where
    F: FnMut(usize) -> bool,
{
    waiting
        .into_iter()
        .filter(|(idx, _, _)| eligible(*idx))
        .min_by(|(_, len_a, enq_a), (_, len_b, enq_b)| {
            let sa = effective_remaining_score(
                *len_a,
                now.saturating_duration_since(*enq_a).as_secs_f64(),
            );
            let sb = effective_remaining_score(
                *len_b,
                now.saturating_duration_since(*enq_b).as_secs_f64(),
            );
            sa.total_cmp(&sb).then_with(|| enq_a.cmp(enq_b))
        })
        .map(|(idx, _, _)| idx)
}

/// Computes the effective admission ceiling for `try_admit_to_lane` given current KV utilization
/// and whether multi-chunk jobs are present (single-chunk waves always retain full `plan_max`
/// for `RSI-0021` `C8/C9 x 4096` burst coalescing).
#[inline]
pub(super) fn effective_lane_admit_cap(
    plan_max: usize,
    kv_util: f64,
    has_multi_chunk: bool,
) -> usize {
    if has_multi_chunk && kv_util > SLIM_PIPELINE_KV_UTIL_THRESHOLD {
        plan_max.min(SLIM_MULTI_CHUNK_PIPELINE_CAP)
    } else {
        plan_max
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tokio::sync::mpsc;

    use super::*;
    use crate::request::{CancellationToken, GenerateRequest, SamplingParams};

    fn fake_lane_job(
        id: u64,
        target: usize,
        computed: usize,
        enqueued_at: Instant,
        in_flight: bool,
    ) -> LaneJob {
        let (tx, _rx) = mpsc::unbounded_channel();
        LaneJob {
            req: GenerateRequest {
                lora_adapter: None,
                id,
                prompt_tokens: vec![1; target + 1],
                vision_images: Vec::new(),
                mrope_positions: None,
                mrope_position_delta: 0,
                sampling: SamplingParams::default(),
                token_mask: None,
                prefix_leader_id: None,
                cancel: CancellationToken::new(),
                tx,
            },
            gdn_slot: 0,
            mtp_slot: -1,
            needs_gdn_reset: false,
            pending_gdn_restore: None,
            in_flight_pin_hash: None,
            in_flight_gdn_save: None,
            checkpoint_targets: Vec::new(),
            periodic_checkpoints: Vec::new(),
            computed_tokens: computed,
            target_lane_tokens: target,
            preempted_generated_tokens: Vec::new(),
            enqueued_at,
            in_flight,
        }
    }

    #[test]
    fn aging_srpt_finishes_shortest_mixed_prompts_continuously() {
        let now = Instant::now();
        let jobs = vec![
            fake_lane_job(1, 16_384, 0, now, false),
            fake_lane_job(2, 12_288, 0, now, false),
            fake_lane_job(3, 8_192, 0, now, false),
            fake_lane_job(4, 4_096, 0, now, false),
        ];
        // Shortest prompt (4K, idx 3) goes first instead of Round-Robin starting at 16K!
        assert_eq!(select_next_lane_job(&jobs, 4096, now), Some(3));
    }

    #[test]
    fn aging_srpt_breaks_equal_length_ties_by_progress_eliminating_rr_lockstep() {
        let now = Instant::now();
        let mut jobs = vec![
            fake_lane_job(1, 16_384, 0, now, false),
            fake_lane_job(2, 16_384, 0, now + Duration::from_millis(1), false),
            fake_lane_job(3, 16_384, 0, now + Duration::from_millis(2), false),
        ];
        assert_eq!(select_next_lane_job(&jobs, 4096, now), Some(0));
        // After chunk 1 finishes on job 0, job 0 has smaller remaining AND higher progress -> continues!
        jobs[0].computed_tokens = 2048;
        assert_eq!(
            select_next_lane_job(&jobs, 4096, now + Duration::from_millis(100)),
            Some(0)
        );
    }

    #[test]
    fn aging_prevents_starvation_of_long_prompt() {
        let t0 = Instant::now();
        let now = t0 + Duration::from_secs(60); // 1 + 60/8 = 8.5x aging boost -> 16384 / 8.5 = 1927 < 4096
        let jobs = vec![
            fake_lane_job(1, 16_384, 0, t0, false),
            fake_lane_job(2, 4_096, 0, now, false),
        ];
        assert_eq!(select_next_lane_job(&jobs, 4096, now), Some(0));
    }

    #[test]
    fn single_chunk_waves_preserve_fifo_order() {
        let now = Instant::now();
        let jobs = vec![
            fake_lane_job(1, 4095, 0, now, false),
            fake_lane_job(2, 2048, 0, now, false),
        ];
        assert_eq!(select_next_lane_job(&jobs, 4096, now), Some(0));
    }

    #[test]
    fn slim_pipeline_cap_throttles_only_under_kv_pressure() {
        assert_eq!(effective_lane_admit_cap(8, 0.30, true), 8);
        assert_eq!(effective_lane_admit_cap(8, 0.70, false), 8);
        assert_eq!(effective_lane_admit_cap(8, 0.70, true), 2);
    }
}
